"""Historical module export for alphahebe.backends.verl.sft."""

if __name__ == "__main__":
    from alphahebe.backends.verl.sft import main

    main()
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.verl.sft")
