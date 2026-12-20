"""Launch the local app with this interpreter, including any project-local dependencies."""
from pathlib import Path
import sys
import os

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0, str(root / "local_packages"))
from streamlit.web import cli

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", str(root / "app.py"), "--server.address=127.0.0.1",
                "--global.developmentMode=false", "--browser.gatherUsageStats=false",
                "--server.fileWatcherType=none", *sys.argv[1:]]
    sys.exit(cli.main())
