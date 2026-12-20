"""Desktop and background worker entry points."""

import argparse
import logging
import sys
import traceback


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

    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import theme
    from .system import user_log_directory

    log_file = user_log_directory() / "terrablender.log"
    logging.basicConfig(filename=log_file, level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    theme.prepare_process()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("TerraBlender")
    app.setOrganizationName("TerraBlender")
    theme.apply(app)

    def report(kind, value, trace):
        # pythonw.exe has no console, so unexpected errors are shown and logged.
        logging.error("Unhandled error", exc_info=(kind, value, trace))
        details = "".join(traceback.format_exception(kind, value, trace))
        box = QMessageBox(QMessageBox.Icon.Critical, "TerraBlender", f"An unexpected error occurred. {value}")
        box.setInformativeText(f"Details were written to {log_file}.")
        box.setDetailedText(details)
        box.exec()

    sys.excepthook = report
    from .ui import MainWindow

    window = MainWindow(arguments.project)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
