#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""
import os
import sys


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "project_v.settings")
    if "--native-thinking-debug" in sys.argv[1:]:
        os.environ["COMPANION_NATIVE_THINKING_DEBUG"] = "1"
        sys.argv = [
            sys.argv[0],
            *[arg for arg in sys.argv[1:] if arg != "--native-thinking-debug"],
        ]
    if "--scratchpad-debug" in sys.argv[1:]:
        os.environ["COMPANION_SCRATCHPAD_DEBUG"] = "1"
        sys.argv = [
            sys.argv[0],
            *[arg for arg in sys.argv[1:] if arg != "--scratchpad-debug"],
        ]
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
