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

reset_head re-initialises one dojo's row in place from its template
of the head (the same Parameter objects, so an optimizer over the bank
stays bound): of_heads gives every dojo one copy of the first head; a
padded bank (metric/padded_heads.py, through of_rows) gives each dojo a
copy of its own, whose parameters fill the leading corner of its row,
zero past it (corner_padded). A trained bank's head is reset through BankAdamW.reset_head
(src/training/resident/bank_optimizers.py), which also clears its
optimizer state. The templates are held outside the module tree, so they are
no bank parameters and .to() does not move them (copy_ crosses devices).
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
        templates: Mapping[str, nn.Module],
    ) -> None:
        """Inputs: shape, dojos (head index h is dojos[h]; distinct, at
            least one), parameters (dotted name -> [H, *shape]: exactly
            shape's parameters), buffers (dotted name -> [H, ...]),
            templates (dojo -> the head module its row resets from, no
            larger than the bank's parameters on any axis; empty without
            parameters).
        Output: none. Side effects: copies the tensors into the bank.
        Exceptions: ValueError for no dojo, repeated dojos, parameters
            other than shape's, a tensor whose first axis is not H, or
            parameters without a template for every dojo.

        Example:
            >>> HeadBank(shape, ["decks.mtg"], {}, {"temperature": torch.tensor([0.07])}, {})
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
        if parameters and set(templates) != set(dojos):
            problems.append(f"templates for {sorted(templates)}, dojos {list(dojos)}")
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
        # Held in a plain dict: as Module attributes they would register,
        # and their parameters would join the bank's
        self._templates: dict[str, nn.Module] = dict(templates) if parameters else {}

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
        template = copy.deepcopy(first)
        templates = {dojo: template for dojo in heads} if parameters else {}
        return cls(shape, list(heads), parameters, buffers, templates)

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
        return cls.of_rows(shape, {dojo: {} for dojo in constants}, constants, {})

    @classmethod
    def of_rows(
        cls,
        shape: HeadShape,
        parameters: Mapping[str, Mapping[str, Tensor]],
        constants: Mapping[str, Mapping[str, Tensor]],
        templates: Mapping[str, nn.Module],
    ) -> "HeadBank":
        """A bank of per-dojo rows (dojo name -> its row's tensors, in head
        index order): each name's tensors stacked (a padded bank's
        already-padded rows: metric/padded_heads.py).

        Inputs: shape, parameters (dojo -> dotted name -> one head's
            tensor; every dojo the same names and shapes), constants
            (likewise, the same dojos in the same order), templates (as
            __init__).
        Output: HeadBank. Side effects: none (the tensors are copied).
        Exceptions: ValueError for no dojo, dojos that differ between
            parameters and constants, or rows that differ in name or
            shape (or as __init__).

        Example:
            >>> HeadBank.of_rows(shape, {"a": params}, {"a": constants}, {"a": head})
        """
        if not constants:
            raise ValueError(f"a head bank {shape.grader} needs a dojo")
        if list(parameters) != list(constants):
            raise ValueError(
                f"parameters for {list(parameters)}, constants for {list(constants)}"
            )
        return cls(
            shape,
            list(constants),
            _stacked_rows("parameters", parameters),
            _stacked_rows("constants", constants),
            templates,
        )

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
        """Re-initialise dojo's row of every parameter in place: its
        template's reset_parameters, then its parameters copied into the
        row's leading corner, zero past it (buffers, the dojo's constants,
        kept).

        Inputs: dojo. Output: none. Side effects: overwrites the row (and
            the template). Exceptions: KeyError for a dojo not in the bank.

        Example:
            >>> bank.reset_head("rarity.mtg")
        """
        row = self._indices[dojo]
        template = self._templates.get(dojo)
        if template is None:
            return  # headless
        # Every submodule's own reset (as MetricHead.reset_parameters walks
        # them), kept here so a bank serves any head module
        for module in template.modules():
            module_reset = getattr(module, "reset_parameters", None)
            if module is not template and callable(module_reset):
                module_reset()
        fresh = dict(template.named_parameters())
        with torch.no_grad():
            for name, _ in self._shape.parameters:
                target = self.parameter_of(name)[row]
                target.copy_(corner_padded(fresh[name], tuple(target.shape), 0.0))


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

    Private helper - consumers are HeadBank.of_heads and _stacked_rows.
    Inputs: tensors (one shape). Output: Tensor. Side effects: none.
    Exceptions: ValueError for shapes that differ.
    """
    return torch.stack([tensor.detach() for tensor in tensors]).clone()


def _stacked_rows(
    kind: str, rows: Mapping[str, Mapping[str, Tensor]]
) -> dict[str, Tensor]:
    """Each name's per-dojo tensors stacked on a new axis 0.

    Private helper - single consumer is HeadBank.of_rows.
    Inputs: kind (for the message), rows (dojo -> name -> tensor, at
        least one dojo). Output: name -> [H, ...]. Side effects: none.
    Exceptions: ValueError for rows that differ in name or shape.
    """
    values = list(rows.values())
    first = {name: tuple(t.shape) for name, t in values[0].items()}
    for dojo, mine in rows.items():
        if {name: tuple(t.shape) for name, t in mine.items()} != first:
            raise ValueError(f"{dojo}'s {kind} are not of the bank's {first}")
    return {name: _stacked([row[name] for row in values]) for name in first}


def _buffer_shapes(head: nn.Module) -> dict[str, tuple[int, ...]]:
    """head's buffers' names and shapes.

    Private helper - single consumer is HeadBank.of_heads.
    Inputs: head. Output: dict. Side effects: none. Exceptions: none.
    """
    return {name: tuple(b.shape) for name, b in head.named_buffers()}


def corner_padded(tensor: Tensor, shape: tuple[int, ...], fill: float) -> Tensor:
    """tensor in the leading corner of a new tensor of shape, fill past it
    (a padded bank's rows: padded_heads.py; a reset row).

    Inputs: tensor, shape (as many axes, each >= tensor's), fill.
    Output: Tensor (tensor's dtype and device). Side effects: none.
    Exceptions: ValueError for a shape smaller than tensor's on any axis.

    Example:
        >>> corner_padded(torch.ones(2), (4,), 0.0)
        tensor([1., 1., 0., 0.])
    """
    if len(shape) != tensor.dim() or any(
        size < own for size, own in zip(shape, tensor.shape)
    ):
        raise ValueError(f"{tuple(tensor.shape)} does not fit in {shape}")
    result = torch.full(shape, fill, dtype=tensor.dtype, device=tensor.device)
    result[tuple(slice(0, own) for own in tensor.shape)] = tensor
    return result
