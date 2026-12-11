import os
from google.colab import drive, userdata

# 1. Mount Google Drive
drive.mount('/content/drive')

# 2. Get your TK-1 token from Colab Secrets
token = userdata.get('TK-1')

username = "ShailajaAnugandula"
repo = "ML_Projects"
email = "anugandulashailaja@gmail.com"
name = "ShailajaAnugandula"

# 3. Clean up old folder and clone WITH your token attached
%cd /content
!rm -rf {repo}
!git clone https://{token}@github.com/{username}/{repo}.git

# 4. Convert all .ipynb notebooks into the repo folder
!jupyter nbconvert --to script "/content/drive/MyDrive/Colab Notebooks/"*.ipynb --output-dir=/content/{repo}/

# 5. Rename all converted .txt files to .py
for filename in os.listdir(f"/content/{repo}"):
    if filename.endswith(".txt"):
        base = os.path.splitext(filename)[0]
        os.rename(f"/content/{repo}/{filename}", f"/content/{repo}/{base}.py")

# 6. Add, commit, and push all .py files
%cd /content/{repo}
!git checkout -b main
!git config --global user.email "{email}"
!git config --global user.name "{name}"

!git add *.py
!git commit -m "Add converted .py scripts from Colab notebooks"
!git push -u origin main


from google.colab import userdata
token = userdata.get('TK-1')

%cd /content/ML_Projects
!git remote set-url origin https://{token}@github.com
!git push -u origin main
