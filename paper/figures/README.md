# Tables and Figures

Each script in this directory generates one table or figure from the paper using Python 3, NumPy, SciPy, and
Matplotlib. The scripts read [`../data/`](../data/README.md) and write PDF plots into `build/` by default, or into an
output folder passed on the command line.

```bash
python3 table1_orbit.py                # Print Table I
python3 table2_quadrotor.py            # Print Table II
python3 fig1_kkt_structure.py          # Write build/fig1_kkt_structure.pdf
python3 fig2_gain_portraits.py         # Write build/fig2_gain_portraits.pdf and print Section V errors
python3 fig3_orbit_scaling.py          # Write build/fig3_orbit_scaling.pdf
python3 fig4_quadrotor_pareto.py       # Write build/fig4_quadrotor_pareto.pdf
```

Figs. 1 and 2 compute everything they plot directly through [`collocation.py`](collocation.py) and
[`scalar_regulator.py`](scalar_regulator.py). Those two modules implement Sections II through V on small problems in a
page of NumPy each. Together they cover the W-transform, the tridiagonal modal KKT system (14), the Spectral Riccati
Equations (22), complex conjugate points, and the rational gain chart (35). They are a good place to read the core
mathematics in code before exploring the CUDA kernels.

Figs. 3 and 4 and both tables read the archived benchmark logs. Under Matplotlib 3.6, the four figure scripts reproduce
the paper's PDFs pixel for pixel. Fig. 5's complex-time continuation of flight Riccati solutions lives in a separate
tool.
