# Linear stability of rotating triangles under arbitrary central forces

J. A. Arredondo (Fundación Universitaria Konrad Lorenz) and A. Cárdenas-Avendaño (Wake Forest University)

Companion material of the manuscript: a Python notebook that reproduces its numbers and figures, and a web page for students.

| Folder | Content |
|---|---|
| `app/triangle_stability.html` | interactive page: build a triangle, see whether it is stable, watch it move |
| `code/routh_triangles.ipynb` | the notebook, with its outputs |
| `code/routh_triangles.py` | all functions used by the notebook: theory, checks and figures |
| `code/values.json` | the numbers quoted in the manuscript, computed and printed values |
| `code/figures/` | the six figures (PDF) |

## The Interactive Application

**[Open the interactive page](https://alejandroc137.github.io/triangle-stability/app/triangle_stability.html)**

You can also download `app/triangle_stability.html` and then open it. It is a single file and needs neither installation nor network.

1. Choose one of the examples, or build a system. **Pick a law** starts from the force and finds the triangle. **Pick a triangle** starts from the three distances and adjusts the strength of each force so that the triangle can rotate rigidly.
2. Set the masses and the size of the nudge.
3. Compare the prediction of the theory with the motion, which is computed from the full equations in the plane.

The examples cover the Sun, Jupiter and Hektor, two moons of Saturn with a small companion, light pressure, oblate and elongated bodies, the Manev, Schwarzschild-type and Lennard-Jones laws, and limiting cases. Each one names the section of the paper it belongs to. To link to an example, add its name to the address, for instance `triangle_stability.html#hektor`. The names are the keys of the list `EXAMPLES` in the file.

The buttons at the top of the page explain how to use it, what stability means and what the calculation leaves out.
## The notebook

```
cd code
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace routh_triangles.ipynb
```

It runs in about ten seconds. `python routh_triangles.py` runs only the checks and stops with an error if a number differs from the printed one. The stored outputs were produced with Python 3.13, NumPy 2.1.3, SciPy 1.15.3, SymPy 1.13.3 and Matplotlib 3.10.0.

| Notebook | Paper |
|---|---|
| 1. The triangle and its notation | Sects. 1 and 2, Fig. 1 |
| 2. From twelve eigenvalues to a cubic | Sect. 3, Theorem 1 |
| 3. The stability criterion and its boundary | Sect. 3.1, Theorem 2 |
| 4. A very light third body and its two resonances | Sect. 3.3, Corollary 4 |
| 5. Energy minimum or rotation-stabilized saddle | Sect. 4, Appendix C, Fig. C.1 |
| 6. Radiation pressure | Sect. 5.1 |
| 7. Oblate bodies | Sect. 5.2, Appendix G, Fig. 2 |
| 8. One law for the three pairs | Sect. 5.3, Fig. 3 |
| 9. The Manev law with mass-dependent coefficients | Appendix F, Fig. F.1 |
| 10. Forces with two equilibrium distances | Sect. 5.4, Appendices D and E, Fig. E.1 |
| 11. All quoted numbers | `values.json` |

## Sources of the Solar System data

- Sun, Jupiter and Hektor: [Burgos-García et al. (2020)](https://doi.org/10.1007/s00332-020-09640-x), J. Nonlinear Sci. 30, 2925 ([arXiv:1812.10852](https://arxiv.org/abs/1812.10852)).
- Saturn, Tethys and Dione: [Jacobson (2022)](https://doi.org/10.3847/1538-3881/ac90c9), AJ 164, 199, Tables 4, 6 and 12.

## Credits

J. A. Arredondo and A. Cárdenas-Avendaño. This material accompanies their paper "Linear stability of triangular relative equilibria under arbitrary central forces". The authors used Claude, an AI model by Anthropic, to generate the notebook, the module `routh_triangles.py` and the interactive page, including their code and texts.
