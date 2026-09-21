"""
deploy/build_space.py
Assembles the deployment bundle for Hugging Face Docker Space in space_build/.
Copies:
- Dockerfile
- README.md (with YAML front matter)
- requirements.txt (pinned)
- .dockerignore
- app.py
- src/
- templates/
- static/
- models/
- artifacts/
Explicitly ensures no dataset files (application_train.csv) or test caches are included.
"""
import os
import shutil
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPACE_BUILD_DIR = os.path.join(PROJECT_ROOT, "space_build")
DEPLOY_DIR = os.path.join(PROJECT_ROOT, "deploy")

def copy_tree_filtered(src, dst, ignore_patterns=None):
    if ignore_patterns is None:
        ignore_patterns = []
    shutil.copytree(
        src, dst,
        ignore=shutil.ignore_patterns(*ignore_patterns),
        dirs_exist_ok=True
    )

def build_space():
    print("=" * 65)
    print("ASSEMBLING HUGGING FACE DOCKER SPACE BUNDLE")
    print(f"Target directory: {SPACE_BUILD_DIR}")
    print("=" * 65)

    if os.path.exists(SPACE_BUILD_DIR):
        print("Cleaning existing space_build directory...")
        shutil.rmtree(SPACE_BUILD_DIR)

    os.makedirs(SPACE_BUILD_DIR, exist_ok=True)

    # 1. Copy deployment configuration files
    print("Copying deployment configs (Dockerfile, README, requirements, .dockerignore)...")
    shutil.copy2(os.path.join(DEPLOY_DIR, "Dockerfile"), os.path.join(SPACE_BUILD_DIR, "Dockerfile"))
    shutil.copy2(os.path.join(DEPLOY_DIR, "README.md"), os.path.join(SPACE_BUILD_DIR, "README.md"))
    shutil.copy2(os.path.join(DEPLOY_DIR, "requirements.txt"), os.path.join(SPACE_BUILD_DIR, "requirements.txt"))
    shutil.copy2(os.path.join(DEPLOY_DIR, ".dockerignore"), os.path.join(SPACE_BUILD_DIR, ".dockerignore"))

    # 2. Copy app.py
    print("Copying app.py...")
    shutil.copy2(os.path.join(PROJECT_ROOT, "app.py"), os.path.join(SPACE_BUILD_DIR, "app.py"))

    # 3. Copy src/
    print("Copying src/...")
    copy_tree_filtered(
        os.path.join(PROJECT_ROOT, "src"),
        os.path.join(SPACE_BUILD_DIR, "src"),
        ignore_patterns=["__pycache__", "*.pyc"]
    )

    # 4. Copy templates/
    print("Copying templates/...")
    copy_tree_filtered(
        os.path.join(PROJECT_ROOT, "templates"),
        os.path.join(SPACE_BUILD_DIR, "templates"),
        ignore_patterns=["__pycache__", "*.pyc"]
    )

    # 5. Copy static/
    print("Copying static/...")
    copy_tree_filtered(
        os.path.join(PROJECT_ROOT, "static"),
        os.path.join(SPACE_BUILD_DIR, "static"),
        ignore_patterns=["__pycache__", "*.pyc"]
    )

    # 6. Copy models/
    print("Copying models/...")
    copy_tree_filtered(
        os.path.join(PROJECT_ROOT, "models"),
        os.path.join(SPACE_BUILD_DIR, "models"),
        ignore_patterns=["__pycache__", "*.pyc", "feedback_log.jsonl", "*.log"]
    )

    # 7. Copy artifacts/
    print("Copying artifacts/ (SHAP background and mean matrices)...")
    copy_tree_filtered(
        os.path.join(PROJECT_ROOT, "artifacts"),
        os.path.join(SPACE_BUILD_DIR, "artifacts"),
        ignore_patterns=["__pycache__", "*.pyc", "baseline_shap_verification.json", "shap_cache_*"]
    )

    # Verification checks
    csv_check = os.path.join(SPACE_BUILD_DIR, "application_train.csv")
    assert not os.path.exists(csv_check), "ERROR: application_train.csv leaked into space_build!"

    bg_check = os.path.join(SPACE_BUILD_DIR, "artifacts", "background_100.npy")
    assert os.path.exists(bg_check), "ERROR: background_100.npy missing from space_build/artifacts!"

    print("\nVerification passed:")
    print("  [OK] application_train.csv excluded (0 MB dataset overhead)")
    print("  [OK] background_100.npy present in artifacts/")
    print("  [OK] All required Space files assembled successfully.")
    print("=" * 65)

if __name__ == "__main__":
    build_space()
