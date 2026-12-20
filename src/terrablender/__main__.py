"""Desktop and background worker entry points."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="terrablender", description="TerraBlender project workspace")
    parser.add_argument("project", nargs="?", help="Path to a project directory or project.json")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.worker:
        from .jobs import Worker
        from .project import Project

        if not arguments.project:
            parser.error("The worker needs a project directory.")
        Worker(Project.open(arguments.project)).run_pending()
        return 0

    from PySide6.QtWidgets import QApplication

    from .ui import MainWindow

    app = QApplication([sys.argv[0]])
    app.setApplicationName("TerraBlender")
    app.setOrganizationName("TerraBlender")
    window = MainWindow(arguments.project)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
