"""Compatibility module for :mod:`alphahebe.backends.megatron.main_pretrain`."""

if __name__ == "__main__":
    from alphacore_cli.pretraining import main

    main()
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.megatron.main_pretrain")
