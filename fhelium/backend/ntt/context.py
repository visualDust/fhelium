"""Provide NTT tables and transforms over a device-local RNS context."""

from __future__ import annotations

import torch

from fhelium.backend.ntt.operations import prepare_transition
from fhelium.backend.ntt.tables import prepare_ntt_tables
from fhelium.backend.rns.context import RnsContext
from fhelium.config.ntt import (
    DEFAULT_CPU_NTT_BACKEND,
    DEFAULT_NTT_BACKEND,
    resolve_ntt_backend_policy,
    validate_ntt_backend_for_log_n,
)


class NttContext:
    r"""Own one NTT policy and its tables, and use shared prepared transforms.

    The context composes an :class:`RnsContext` whose parameter tensor is
    passed unchanged to native NTT executors. Transform methods preserve prime
    rows and operand storage unless the method is the functional
    :meth:`forward_to_montgomery` variant. Each transform identifies the rows of
    ``[*batch, limb, N]`` operands as a complete Q or QP chain basis by their
    count, as consecutive rows from ``parameter_row_start``, or as arbitrary
    catalog rows ``prime_ids``.
    """

    def __init__(
        self,
        rns_context: RnsContext,
        ntt_backend: str | None = None,
    ) -> None:
        if not isinstance(rns_context, RnsContext):
            raise TypeError("NttContext requires an RnsContext")
        self.rns_context = rns_context
        self._tensor_operands: dict[
            tuple[tuple[int, ...], bool], tuple[torch.Tensor, ...]
        ] = {}
        self.device = rns_context.device
        self.parameters = rns_context.parameters
        if ntt_backend is None:
            ntt_backend = (
                DEFAULT_CPU_NTT_BACKEND
                if self.device.type == "cpu"
                else DEFAULT_NTT_BACKEND
            )
        self.ntt_policy = resolve_ntt_backend_policy(ntt_backend)
        validate_ntt_backend_for_log_n(
            self.ntt_policy, self.parameters.ring.logN
        )
        if (
            self.device.type == "cpu"
            and self.ntt_policy.name != DEFAULT_CPU_NTT_BACKEND
        ):
            raise ValueError(
                "CPU execution currently requires ntt_backend="
                f"{DEFAULT_CPU_NTT_BACKEND!r}"
            )
        self.ntt_backend_name = self.ntt_policy.name
        self.ntt_tables = prepare_ntt_tables(
            self.ntt_policy,
            rns_context.modulus_values,
            self.parameters.ring.logN,
            rns_params=rns_context.rns_parameter_tensor,
        )

    def _active_prime_ids(
        self,
        a: torch.Tensor,
        *,
        include_p: bool,
        parameter_row_start: int | None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> tuple[int, ...]:
        if prime_ids is not None:
            if a.size(-2) != len(prime_ids):
                raise ValueError(
                    "NTT operand row count does not match prime_ids: "
                    f"rows={a.size(-2)}, prime_ids={prime_ids}"
                )
            return tuple(prime_ids)
        return self.rns_context.prime_ids_for(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
        )

    def tensor_operands(
        self, prime_ids: tuple[int, ...], *, inverse: bool
    ) -> tuple[torch.Tensor, ...]:
        """Return native numerical tables in the selected row order and direction.

        Parameter generation belongs to this context. The returned Tensors can
        be supplied directly or bound as materials of a compiled function.
        """
        cache = self._tensor_operands
        identity = (prime_ids, inverse)
        cached = cache.get(identity)
        if cached is not None:
            return cached
        executor = self.ntt_tables
        direction = "inverse" if inverse else "forward"
        parameters = self.rns_context.rns_parameters_for_prime_ids(prime_ids)
        contiguous = prime_ids == tuple(
            range(prime_ids[0], prime_ids[0] + len(prime_ids))
        )
        rows = slice(prime_ids[0], prime_ids[0] + len(prime_ids))
        indices = (
            None
            if contiguous
            else torch.tensor(
                prime_ids, dtype=torch.long, device=self.rns_context.device
            )
        )

        def select(table):
            return (
                table[rows]
                if indices is None
                else table.index_select(0, indices)
            )

        if self.ntt_backend_name == "radix2_indexed":
            result = (
                parameters,
                select(getattr(executor, f"{direction}_twiddles")).contiguous(),
                getattr(executor, f"{direction}_even_indices"),
                getattr(executor, f"{direction}_odd_indices"),
            )
        elif self.ntt_backend_name.startswith("radix2_compact"):
            result = (
                parameters,
                select(getattr(executor, f"{direction}_twiddles")).contiguous(),
            )
        else:
            result = (
                parameters,
                select(
                    getattr(executor, f"{direction}_outer_twiddles")
                ).contiguous(),
                select(getattr(executor, f"{direction}_radix_root_powers")),
            )
        cache[identity] = result
        return result

    def _transform(
        self,
        a: torch.Tensor,
        ids: tuple[int, ...],
        transition: str,
        *,
        in_place: bool = True,
    ) -> torch.Tensor:
        operands = (
            a,
            *self.tensor_operands(
                ids, inverse=transition.startswith("inverse")
            ),
        )
        return prepare_transition(
            transition, self.ntt_backend_name, in_place=in_place
        )(operands)

    def forward_montgomery_(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> None:
        r"""Apply the negacyclic forward NTT to Montgomery residues in place."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        self._transform(a, ids, "forward_montgomery_")

    def forward_to_montgomery_(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> None:
        r"""Apply forward NTT and standard-to-Montgomery conversion in place."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        self._transform(a, ids, "forward_to_montgomery_")

    def forward_to_montgomery(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        r"""Return the non-aliasing forward NTT/Montgomery transition."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        return self._transform(a, ids, "forward_to_montgomery_", in_place=False)

    def inverse_montgomery_(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> None:
        r"""Apply normalized inverse NTT and keep Montgomery form."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        self._transform(a, ids, "inverse_montgomery_")

    def inverse_to_standard_lazy_(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> None:
        r"""Inverse NTT to coefficient/standard lazy residues in place."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        self._transform(a, ids, "inverse_to_standard_lazy_")

    def inverse_to_standard_(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> None:
        r"""Inverse NTT to coefficient/standard reduced residues in place."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        self._transform(a, ids, "inverse_to_standard_")

    def inverse_to_centered_(
        self,
        a: torch.Tensor,
        *,
        include_p: bool = False,
        parameter_row_start: int | None = None,
        prime_ids: tuple[int, ...] | None = None,
    ) -> None:
        r"""Inverse NTT to centered coefficient/standard residues in place."""

        ids = self._active_prime_ids(
            a,
            include_p=include_p,
            parameter_row_start=parameter_row_start,
            prime_ids=prime_ids,
        )
        self._transform(a, ids, "inverse_to_centered_")

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        return (
            f"NttContext(backend={self.ntt_backend_name!r}, "
            f"logN={self.parameters.ring.logN}, "
            f"device={self.device}, ntt_policy={self.ntt_policy})"
        )
