# Upload This Project To GitHub

This guide uses Git in the VS Code terminal. The project already has a README and `.gitignore`; the dataset, Python environments, and training-only weight files are excluded from upload. The portable inference model is included so the app can run after cloning.

## 1. Create A GitHub Repository

1. Sign in at [github.com](https://github.com) and choose **New repository**.
2. Use a name such as `ai-garbage-classification-sorting`.
3. Choose **Public** for a portfolio project or **Private** if your instructor requires it or you prefer not to share it yet.
4. Do not select options to add a README, `.gitignore`, or license. These files already exist in your project folder.
5. Create the repository and leave its page open. Copy the HTTPS repository address; it looks like `https://github.com/YOUR-USERNAME/ai-garbage-classification-sorting.git`.

## 2. Open The Correct Folder

In VS Code, choose **File > Open Folder** and open the folder named `garbage classification and sorting polished` on your Desktop. Open **Terminal > New Terminal**.

## 3. Prepare And Review The Local Files

Run these commands one at a time:

```powershell
git init -b main
git status --short
git add .
git status --short
```

Review the second status list. It should include your Python files, Markdown documents, requirements, `.gitignore`, and the portable `.keras` model. It should not list `dataset/garbage_classification`, `.venv`, `tf_env`, `__pycache__`, or `garbage_weights.weights.h5`.

## 4. Save The First Version

```powershell
git commit -m "Add garbage classification project"
```

If Git says it does not know your name or email, set them using the name and email you want shown on commits, then repeat the commit:

```powershell
git config --global user.name "Your Name"
git config --global user.email "YOUR-EMAIL"
```

## 5. Connect And Upload

Replace the sample address with the HTTPS URL you copied from your new GitHub repository:

```powershell
git remote add origin https://github.com/YOUR-USERNAME/ai-garbage-classification-sorting.git
git remote -v
git push -u origin main
```

Git may open a browser window for GitHub sign-in. After the push succeeds, refresh the GitHub repository page; your README and project files should appear there.

## If You See An Error

- **`remote origin already exists`**: run `git remote -v` and check the address before changing anything.
- **GitHub asks you to pull first**: the remote repository was probably initialized with files. For a first upload, create a new empty repository without a README, `.gitignore`, or license.
- **A large-file warning**: the portable model is about 18 MB. GitHub permits command-line uploads below 100 MB per file, but warns above 50 MiB. Do not add the dataset or the separate training weights.
- **Authentication failure**: complete the browser sign-in prompt, then retry `git push -u origin main`.
