#!/usr/bin/env python3
"""AFRISOV DATA MAP - Lanceur principal. Usage: python start.py"""
import subprocess
import sys
import os

PACKAGES = [
    "streamlit", "pandas", "numpy", "scikit-learn", "xgboost",
    "joblib", "matplotlib", "seaborn", "plotly", "scipy",
    "statsmodels", "python-dotenv"
]


def main():
    sep = "=" * 60
    print(sep)
    print("AFRISOV DATA MAP - Demarrage")
    print(sep)
    print("\nInstallation/verification des dependances...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install"] + PACKAGES
        + ["--quiet", "--exists-action", "i"],
        check=False
    )
    print("Dependances OK\n")

    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    if not os.path.exists(app):
        print("ERREUR: app.py introuvable dans: " + os.path.dirname(app))
        sys.exit(1)

    print("Lancement Streamlit sur: http://localhost:8501")
    print("Pour arreter: Ctrl+C")
    print(sep + "\n")

    cmd = [
        sys.executable, "-m", "streamlit", "run", app,
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
        "--browser.gatherUsageStats", "false",
        "--server.headless", "true"
    ]

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nApplication arretee proprement.")
    except subprocess.CalledProcessError as e:
        print("Erreur de lancement: " + str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
