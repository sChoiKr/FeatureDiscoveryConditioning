# Packaging validation

- All Python source files parsed successfully.
- All supplied result JSON files parsed successfully (111 consistency and 36 alternative runs).
- Tested synthetic geometry at kappa=20 for all three configurations, verifying condition number and exactly five active features with no true target co-activation at q=0.
- Executed the new saved-mode wrapper in an isolated workdir; both reporting scripts succeeded and regenerated all five appendix PDF figures.
- All three regenerated appendix TeX tables (tab_cons, tab_gate, tab_alt) matched the supplied tables byte for byte.
- Reporting environment: Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8.
- Fresh retraining and installation of the pinned training environment were not tested. PyTorch was not installed in the checking environment.
- SHA256SUMS records the delivered file bytes before ZIP creation.
