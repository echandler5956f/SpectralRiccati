# Indirect Shooting Reference Solution

The reference optimum `J* = 2.535084846690e-04` used in Fig. 3(b) comes from none of the direct collocation solvers in
the comparison. Instead, `shoot_orbit` solves Pontryagin's necessary conditions directly by indirect shooting.
Boost.Odeint integrates the coupled state and costate equations across the horizon, and Newton's method solves for the
three unknown initial costates. Starting from zero terminal cost, where the exact costates vanish, the program ramps the
terminal penalty to full weight in continuation steps and polishes the final solve in 128-bit quadruple-precision
arithmetic.

```bash
cmake -B build -DSRE_PAPER_PARTS=shooting
cmake --build build --target shoot_orbit
build/paper/orbit/reference/shoot_orbit
```

The program requires only Boost headers and GCC's `libquadmath`, runs on a single CPU core, and finishes in a few
minutes. Each output line reports one continuation or refinement pass with its objective, terminal residual, final
radius and angle, and integrator step count. Comparing passes across tighter tolerances and extrapolation confirms all
twelve digits of `J*`.
