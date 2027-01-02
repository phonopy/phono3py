# Si lattice thermal conductivity

The default file name for the TURBOMOLE interface is `control`, so the
`-c control` parameter is not needed.

1. Create displaced supercells (2x2x2 conventional cell for 3rd order FC, 3x3x3
   conventional cell for 2nd order FC):

   ```
   % phono3py-init --turbomole --dim="2 2 2" --dim-fc2="3 3 3" -d
   ```

   Complete TURBOMOLE inputs can be prepared manually.

2. Run the supercell inputs with TURBOMOLE. Here the supercells have been
   pre-calculated (`outputs.tar.gz`).

3. Collect forces:

   ```
   % phono3py-init --cf3 supercell-*
   % phono3py-init --cf2 supercell_fc2-*
   ```

   Here the pre-calculated forces are available as `FORCES_FC2` and `FORCES_FC3`.

4. Create 2nd and 3rd order force constant files `fc2.hdf5` and `fc3.hdf5`:

   ```
   % phono3py
   ```

5. Thermal conductivity calculation:

   ```
   % phono3py --mesh="20 20 20" --br --v5
   ```

   The results are for the primitive 2-atom cell, which is found automatically.
   `--br` invokes the relaxation time approximation. With 20x20x20 mesh, the
   lattice thermal conductivity at 300 K is 145 W m^-1 K^-1.

   `--v5` turns on the options that will be the default in phono3py v5.0.

<!-- CHANGE-AT-V5: remove --v5 from this file. -->
