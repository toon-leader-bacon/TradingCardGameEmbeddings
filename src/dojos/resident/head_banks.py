"""Head banks: one per head shape, holding every dojo's head of that
shape stacked (plans/archive/step_program.md, "Head banks": one per head shape).

A bank's parameters and buffers are its dojos' head modules', each
stacked on a new leading axis: parameter `readout.mlp.0.weight` of
shape S is a bank parameter of [H, *S], row h dojo h's. Buffers are the
per-dojo constants a grader reads (a regression's mean, std and
location, a class prior, ...) and, for a headless shape, the values a
dojo grades with (a contrastive dojo's temperature). Graders read them
by the head module's dotted names; a lesson's head index picks its
dojo's row.

reset_head re-initialises one dojo's row in place from a template of
the head (the same Parameter objects, so an optimizer over the bank
stays bound). A trained bank's head is reset through BankAdamW.reset_head
(src/training/resident/bank_optimizers.py), which also clears its
optimizer state. The template is held outside the module tree, so it is
no bank parameter and .to() does not move it (copy_ crosses devices).
"""

import copy
from typing import Iterator, Mapping, Sequence

import torch
from torch import Tensor, nn

from src.dojos.resident.head_shapes import HeadShape

# Dotted module names cannot key a ParameterDict: "." becomes this
_NAME_SEPARATOR = "__"


class HeadBank(nn.Module):
    """One head shape's dojos' heads and constants, stacked. of_heads
    builds a bank of head modules; __init__ directly is for headless
    shapes (buffers only, such as a contrastive dojo's temperature)."""

    def __init__(
        self,
        shape: HeadShape,
        dojos: Sequence[str],
        parameters: Mapping[str, Tensor],
        buffers: Mapping[str, Tensor],
        template: nn.Module | None,
    ) -> None:
        """Inputs: shape, dojos (head index h is dojos[h]; distinct, at
            least one), parameters (dotted name -> [H, *shape]: exactly
            shape's parameters), buffers (dotted name -> [H, ...]),
            template (one head module to reset rows from; None without
            parameters).
        Output: none. Side effects: copies the tensors into the bank.
        Exceptions: ValueError for no dojo, repeated dojos, parameters
            other than shape's, a tensor whose first axis is not H, or
            parameters without a template.

        Example:
            >>> HeadBank(shape, ["decks.mtg"], {}, {"temperature": torch.tensor([0.07])}, None)
        """
        super().__init__()
        count = len(dojos)
        expected = {name for name, _ in shape.parameters}
        problems: list[str] = []
        if count == 0 or len(set(dojos)) != count:
            problems.append(f"dojos {list(dojos)} are not distinct and at least one")
        if set(parameters) != expected:
            problems.append(
                f"parameters {sorted(parameters)}, the shape's {sorted(expected)}"
            )
        if parameters and template is None:
            problems.append("parameters without a template")
        for name, tensor in {**parameters, **buffers}.items():
            if tensor.shape[:1] != (count,):
                problems.append(f"{name} is {tuple(tensor.shape)}, not [{count}, ...]")
        if problems:
            raise ValueError(f"head bank {shape.grader}: {'; '.join(problems)}")
        self._shape = shape
        self._dojos = tuple(dojos)
        self._indices = {dojo: index for index, dojo in enumerate(dojos)}
        self.weights = nn.ParameterDict(
            {
                _key(name): nn.Parameter(t.detach().clone())
                for name, t in parameters.items()
            }
        )
        for name, tensor in buffers.items():
            self.register_buffer(_key(name), tensor.detach().clone())
        self._buffer_names = frozenset(buffers)
        # Held in a tuple: as a Module attribute it would register, and its
        # parameters would join the bank's
        self._template: tuple[nn.Module | None] = (template,)

    @classmethod
    def of_heads(cls, shape: HeadShape, heads: Mapping[str, nn.Module]) -> "HeadBank":
        """A bank of heads (dojo name -> its head module, in head index
        order): every named parameter and buffer stacked, a copy of the
        first head as the template.

        Inputs: shape (every head's), heads (at least one).
        Output: HeadBank (on the heads' device). Side effects: none on
            the heads (their tensors are copied).
        Exceptions: ValueError for no head, or a head of another shape
            (HeadShape.of_head disagrees on parameters, or buffers differ
            in name or shape).

        Example:
            >>> bank = HeadBank.of_heads(dojo.head_shape(), {dojo.name: dojo.head()})
        """
        if not heads:
            raise ValueError(f"a head bank {shape.grader} needs a head")
        modules = list(heads.values())
        first = modules[0]
        buffer_shapes = _buffer_shapes(first)
        for dojo, head in heads.items():
            mine = tuple((n, tuple(p.shape)) for n, p in head.named_parameters())
            if mine != shape.parameters or _buffer_shapes(head) != buffer_shapes:
                raise ValueError(
                    f"{dojo}'s head is not of the bank's shape {shape.name}"
                )
        parameters = {
            name: _stacked([dict(m.named_parameters())[name] for m in modules])
            for name, _ in shape.parameters
        }
        buffers = {
            name: _stacked([dict(m.named_buffers())[name] for m in modules])
            for name in buffer_shapes
        }
        template = copy.deepcopy(first) if parameters else None
        return cls(shape, list(heads), parameters, buffers, template)

    @classmethod
    def of_constants(
        cls, shape: HeadShape, constants: Mapping[str, Mapping[str, Tensor]]
    ) -> "HeadBank":
        """A headless bank (dojo name -> its constants, in head index
        order): each constant stacked, no parameters.

        Inputs: shape (parameterless), constants (at least one dojo, every
            dojo the same names and shapes).
        Output: HeadBank. Side effects: none.
        Exceptions: ValueError for no dojo, or dojos whose constants
            differ in name or shape (or as __init__).

        Example:
            >>> HeadBank.of_constants(shape, {"decks.mtg": dojo.bank_constants()})
        """
        if not constants:
            raise ValueError(f"a head bank {shape.grader} needs a dojo")
        values = list(constants.values())
        first = {name: tuple(t.shape) for name, t in values[0].items()}
        for dojo, mine in constants.items():
            if {name: tuple(t.shape) for name, t in mine.items()} != first:
                raise ValueError(f"{dojo}'s constants are not of the bank's {first}")
        buffers = {name: _stacked([v[name] for v in values]) for name in first}
        return cls(shape, list(constants), {}, buffers, None)

    @property
    def shape(self) -> HeadShape:
        """Its head shape. Inputs: none. Output: HeadShape. Side effects:
        none. Exceptions: none."""
        return self._shape

    @property
    def dojos(self) -> tuple[str, ...]:
        """Its dojos in head index order. Inputs: none. Output: tuple.
        Side effects: none. Exceptions: none."""
        return self._dojos

    @property
    def headless(self) -> bool:
        """Whether it holds no trained weights (constants only, as a
        contrastive bank's temperatures). Inputs: none. Output: bool.
        Side effects: none. Exceptions: none."""
        return next(self.parameters(), None) is None

    @property
    def head_count(self) -> int:
        """H. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self._dojos)

    def head_index(self, dojo: str) -> int:
        """dojo's row. Inputs: dojo. Output: int. Side effects: none.
        Exceptions: KeyError for a dojo not in the bank."""
        return self._indices[dojo]

    def parameter_of(self, name: str) -> Tensor:
        """The stacked parameter name ([H, *shape]).

        Inputs: name (the head module's dotted name).
        Output: Tensor (the bank's Parameter). Side effects: none.
        Exceptions: KeyError naming the bank's parameters.

        Example:
            >>> bank.parameter_of("readout.mlp.0.weight").shape
            torch.Size([37, 256, 768])
        """
        key = _key(name)
        if key not in self.weights:
            names = [n for n, _ in self._shape.parameters]
            raise KeyError(f"no parameter {name!r} in the bank; it holds {names}")
        return self.weights[key]

    def constant_of(self, name: str) -> Tensor:
        """The stacked buffer name ([H, ...]).

        Inputs: name. Output: Tensor. Side effects: none.
        Exceptions: KeyError naming the bank's buffers.

        Example:
            >>> bank.constant_of("readout.mean").shape
            torch.Size([37])
        """
        if name not in self._buffer_names:
            raise KeyError(
                f"no buffer {name!r} in the bank; it holds {sorted(self._buffer_names)}"
            )
        result: Tensor = getattr(self, _key(name))
        return result

    def has_parameter(self, name: str) -> bool:
        """Whether the bank holds parameter name. Inputs: name. Output:
        bool. Side effects: none. Exceptions: none."""
        return _key(name) in self.weights

    def reset_head(self, dojo: str) -> None:
        """Re-initialise dojo's row of every parameter in place: the
        template's reset_parameters, then its parameters copied into the
        row (buffers, the dojo's constants, kept).

        Inputs: dojo. Output: none. Side effects: overwrites the row (and
            the template). Exceptions: KeyError for a dojo not in the bank.

        Example:
            >>> bank.reset_head("rarity.mtg")
        """
        row = self._indices[dojo]
        (template,) = self._template
        if template is None:
            return
        # Every submodule's own reset (as MetricHead.reset_parameters walks
        # them), kept here so a bank serves any head module
        for module in template.modules():
            module_reset = getattr(module, "reset_parameters", None)
            if module is not template and callable(module_reset):
                module_reset()
        fresh = dict(template.named_parameters())
        with torch.no_grad():
            for name, _ in self._shape.parameters:
                self.parameter_of(name)[row].copy_(fresh[name])


class HeadBanks(nn.Module):
    """Every head shape's bank in a run."""

    def __init__(self, banks: Sequence[HeadBank]) -> None:
        """Inputs: banks (one per head shape, distinct names).
        Output: none. Side effects: none.
        Exceptions: ValueError for two banks of one shape.
        """
        super().__init__()
        names = [bank.shape.name for bank in banks]
        if len(set(names)) != len(names):
            raise ValueError("one bank per head shape")
        self.banks = nn.ModuleList(banks)
        self._index = {name: index for index, name in enumerate(names)}

    def bank_of(self, shape: HeadShape) -> HeadBank:
        """shape's bank, keyed by shape.name.

        Inputs: shape. Output: HeadBank. Side effects: none.
        Exceptions: KeyError for a shape without a bank.
        """
        result = self.banks[self._index[shape.name]]
        assert isinstance(result, HeadBank)
        return result

    def __iter__(self) -> Iterator[HeadBank]:
        """The banks in order. Inputs: none. Output: iterator.
        Side effects: none. Exceptions: none."""
        for bank in self.banks:
            assert isinstance(bank, HeadBank)
            yield bank


def _key(name: str) -> str:
    """A dotted name as a ParameterDict / buffer key.

    Private helper - consumers are HeadBank's accessors.
    Inputs: name. Output: str. Side effects: none. Exceptions: none.
    """
    return name.replace(".", _NAME_SEPARATOR)


def _stacked(tensors: Sequence[Tensor]) -> Tensor:
    """tensors stacked on a new axis 0, detached copies.

    Private helper - consumers are HeadBank.of_heads and of_constants.
    Inputs: tensors (one shape). Output: Tensor. Side effects: none.
    Exceptions: ValueError for shapes that differ.
    """
    return torch.stack([tensor.detach() for tensor in tensors]).clone()


def _buffer_shapes(head: nn.Module) -> dict[str, tuple[int, ...]]:
    """head's buffers' names and shapes.

    Private helper - single consumer is HeadBank.of_heads.
    Inputs: head. Output: dict. Side effects: none. Exceptions: none.
    """
    return {name: tuple(b.shape) for name, b in head.named_buffers()}
