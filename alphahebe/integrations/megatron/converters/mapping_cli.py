"""Compatibility module for :mod:`alphahebe.backends.megatron.converters.mapping_cli`."""

if __name__ == "__main__":
    from alphacore_cli.checkpoint_mapping import main

    main()
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.megatron.converters.mapping_cli")
