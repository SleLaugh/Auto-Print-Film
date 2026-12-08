# 本地单分支送测与发布

在项目父目录 `/data/code/Auto-Print-Film` 下，打开 `dev/` 开发，打开 `test/` 验收和发布。两个目录各有独立的 Git 仓库，都使用 `main`。只有从测试目录发布时才需要连接 GitHub。

```mermaid
flowchart LR
    D["开发目录 main"] -->|"提交后 git push"| T["本机测试目录 main"]
    T --> Q{"测试通过？"}
    Q -->|"否，回开发目录修复"| D
    Q -->|"是，在测试目录 git push"| G["现有 GitHub 仓库 main"]
```

| 在哪里操作 | 用途 | 无参数 `git push` 的目的地 |
| --- | --- | --- |
| `/data/code/Auto-Print-Film/dev` | 编辑、提交、送测 | `test` 指向本机测试目录 |
| `/data/code/Auto-Print-Film/test` | 测试、病例验收、发布 | `origin` 指向现有 GitHub 仓库 |

## 日常操作

### 1. 在开发目录提交并送测

```bash
cd /data/code/Auto-Print-Film/dev
git status --short
git add -p
git diff --cached
git commit -m "说明这次修改"
git push
```

`git add -p` 可以逐段选择已跟踪文件的改动。新文件用 `git add -- 文件路径` 加入。可以在本地积累多次提交，准备好后再执行一次 `git push`。送测成功后，测试目录的文件会自动更新到该提交。开发目录保留原有的 GitHub 地址，显式执行 `git push origin main` 会绕过送测。

### 2. 在测试目录验收

```bash
cd /data/code/Auto-Print-Film/test
git status --short
git log -1 --oneline
bash scripts/test.sh
```

以工作区干净时显示的提交号记录本轮验收版本。测试期间可以在开发目录继续修改和提交，等这一轮结束再送下一版。涉及影像输出时，用该测试目录的代码跑代表性病例，每个任务使用独立的 `-o` 目录。

### 3. 根据结果修复或发布

- **未通过**时，回开发目录修复，提交并重新送测，再从第 2 步验收。
- **通过**时，在测试目录执行以下命令。确认工作区干净、提交号与本轮验收记录一致后，再执行最后一行。

```bash
cd /data/code/Auto-Print-Film/test
git status --short
git log -1 --oneline
git push
```

如果测试期间已收到新版，先对新版重新验收。若 GitHub 因远端有新提交而拒绝发布，在开发目录获取并整合远端改动，然后重新送测、验收。

### 4. 需要撤回已发布的普通提交时

在开发目录用 `git log --oneline` 找到要撤回的提交，执行 `git revert 提交号` 生成撤回提交，再按第 1 至 3 步送测、验收和发布。这样可以沿历史追溯原修改与撤回记录。

## 首次搭建或换机重建

以下命令适用于开发目录已检出 `main`、`origin` 已指向项目远端、测试目录和名为 `test` 的远端尚未创建的情况。已配置好的机器直接使用上面的日常操作。

```bash
cd /data/code/Auto-Print-Film/dev
test_repo=/data/code/Auto-Print-Film/test
git clone --no-local --single-branch --branch main . "$test_repo"
git -C "$test_repo" remote set-url origin "$(git remote get-url origin)"
git -C "$test_repo" remote set-url --push origin "$(git remote get-url --push origin)"
git -C "$test_repo" config receive.denyCurrentBranch updateInstead
git -C "$test_repo" config branch.main.pushRemote origin
git -C "$test_repo" config push.default current
git remote add test "$test_repo"
git config branch.main.pushRemote test
git config push.default current
```

`updateInstead` 允许送测时更新测试目录已检出的 `main` 和对应文件。如果测试目录有受跟踪文件被改动或已暂存，Git 会拒绝送入新提交。此时在测试目录运行 `git status` 和 `git diff`，先确认并保存需要保留的改动，恢复干净状态后再送测。

测试目录使用独立的 Python 环境。下面是本机 Python 3.11 的路径，换机时可替换为当地的 Python 3.10 或 3.11 解释器。

```bash
cd /data/code/Auto-Print-Film/test
/opt/apf-python/cpython-3.11-linux-x86_64-gnu/bin/python -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
```

核对推送目标时，在两个目录分别执行 `git config --get branch.main.pushRemote`。开发目录应显示 `test`，测试目录应显示 `origin`。送测后，两边执行 `git rev-parse HEAD` 应得到相同的提交号。
