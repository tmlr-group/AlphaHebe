"""Compatibility module for :mod:`alphahebe.backends.verl.off_policy`."""

if __name__ == "__main__":
    from alphacore_cli.off_policy import main

    main()
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.verl.off_policy")
