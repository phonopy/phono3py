# SPDX-License-Identifier: BSD-3-Clause
"""Container of fc2 and fc3."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray


@dataclasses.dataclass(frozen=True)
class ForceConstants:
    """Force constants fc2 and fc3, and the data that describe them.

    This class only holds force constants already computed. It does not know
    how they were computed, nor the crystal structure. The array indices are
    those of the atoms in the supercell and primitive cell used to compute them,
    e.g., those of Phono3py. The attributes cannot be set. Use ``with_fc2`` or
    ``with_fc3`` to obtain an instance with other force constants.

    ``s`` and ``p`` below are the numbers of atoms in the supercell and the
    primitive cell. The supercells of fc2 and fc3 can be different.

    Attributes
    ----------
    fc2 : ndarray or None
        Second-order force constants.
        shape=(p, s, 3, 3) or (s, s, 3, 3), dtype='double', order='C'
    fc2_cutoff : float or None
        Cutoff distance in Angstroms with which fc2 was computed. None if no
        cutoff was specified or it is not known.
    fc3 : ndarray or None
        Third-order force constants.
        shape=(p, s, s, 3, 3, 3) or (s, s, s, 3, 3, 3), dtype='double',
        order='C'
    fc3_nonzero_indices : ndarray or None
        1 for the atom triplets of fc3 to be used, 0 for those to be ignored.
        None means that all of them are used.
        shape=fc3.shape[:3], dtype='byte', order='C'
    fc3_cutoff : float or None
        Cutoff distance in Angstroms with which fc3 was computed. None if no
        cutoff was specified or it is not known.

    """

    fc2: NDArray[np.double] | None = None
    fc2_cutoff: float | None = None
    fc3: NDArray[np.double] | None = None
    fc3_nonzero_indices: NDArray[np.byte] | None = None
    fc3_cutoff: float | None = None

    def with_fc2(
        self, fc2: NDArray[np.double] | None, cutoff: float | None = None
    ) -> ForceConstants:
        """Return a new instance with the given fc2 and the same fc3.

        The cutoff of the previous fc2 is not taken over.

        """
        return dataclasses.replace(self, fc2=fc2, fc2_cutoff=cutoff)

    def with_fc3(
        self,
        fc3: NDArray[np.double] | None,
        nonzero_indices: NDArray[np.byte] | None = None,
        cutoff: float | None = None,
    ) -> ForceConstants:
        """Return a new instance with the given fc3 and the same fc2.

        The nonzero indices and cutoff of the previous fc3 are not taken over.

        """
        return dataclasses.replace(
            self,
            fc3=fc3,
            fc3_nonzero_indices=nonzero_indices,
            fc3_cutoff=cutoff,
        )
