"""Historical module export for alphahebe.backends.verl.prepare_dpo_reference."""

if __name__ == "__main__":
    from alphahebe.backends.verl.prepare_dpo_reference import main

    main()
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.verl.prepare_dpo_reference")
