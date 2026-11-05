"""Expose the fixed workflow command to the Core application."""


def main():
    """Delegate the command to the Core application."""
    from alphacore_cli.improvement.pipeline import main

    return main()


if __name__ == "__main__":
    main()
