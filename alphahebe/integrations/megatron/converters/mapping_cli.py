"""Forward the legacy checkpoint mapping command to the Core application."""


def main():
    from alphacore_cli.checkpoint_mapping import main as cli_main

    return cli_main()


if __name__ == "__main__":
    main()
