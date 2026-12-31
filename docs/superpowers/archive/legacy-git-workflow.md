# 本地单分支送测与发布（旧 Git 流程）

> 本文只用于回查原 Git 工作区。当前切图服务使用 [SVN 协作与 Git 发布](../../../README.md#svn-协作)。请勿用下文的同步按钮或推送命令送测。

Git 的本地远端使用解析后的绝对路径。

日常只记两个位置：在 VS Code 的 **dev** 行点「同步更改」是本机送测，在 **test** 行点「同步更改」是向 GitHub 同步。发布时，以已经验收的提交号为准。

```mermaid
flowchart LR
    D["dev · main<br/>选择文件或改动行，提交"] -->|"本地送测"| T["test · main<br/>自动收到完整提交，验收"]
    T -->|"失败，回 dev 修复或撤回"| D
    T -->|"通过，从 test 发布"| G["GitHub · main"]
```

| 位置 | 用途 | 本地 main 跟踪谁 | 默认推送到 |
| --- | --- | --- | --- |
| `$HOME/code/Auto-Print-Film/dev` | 开发、暂存、提交 | `test/main` | 本机 `$HOME/code/Auto-Print-Film/test` |
| `$HOME/code/Auto-Print-Film/test` | 验收、发布 | `origin/main` | GitHub 的 `SleLaugh/Auto-Print-Film` |

## 从修改到发布

1. **在 dev 选择本轮内容。** 在 VS Code 源代码管理的 `dev` 行，暂存需要送测的文件或选定行，写说明并提交。可以累计多个本地提交再送测。终端可用 `git add -p` 选择已跟踪文件的部分改动，用 `git add -- 文件路径` 加入新文件。
2. **在 dev 点「同步更改」。** `dev` 的上游和默认推送目标都指向本机 `test`。终端等价的送测操作是进入 `dev` 执行 `git push`，也可以明确执行 `git push test main`。开发目录的 `origin` 仍指向 GitHub，显式执行 `git push origin main` 会绕过本地验收。
3. **在 test 确认收件并验收。** 送测成功时，Git 自动更新 `test/main` 和测试目录中的文件，直接打开即可。整批已提交的内容一起到达，Git 历史保留原提交。VS Code 的「更改」显示工作区里尚未提交的修改，所以收件后此处通常为空。记录测试目录的提交号，再按本轮改动运行测试；并行病例使用不同的 `-o` 输出目录。验收期间可以继续在 `dev` 开发和提交，等本轮结束再送下一版。
4. **通过后从 test 发布。** 在 `test` 确认工作区干净、提交号与验收记录一致，然后执行 `git push`。在 VS Code 点 `test` 的「同步更改」会先拉取、再推送。若看到 `↓`，先停下，在 `dev` 核对并整合 GitHub 上的新提交，再送测验收。若只想发布已测版本，用终端 `git push`；远端历史有分叉时，Git 会拒绝普通推送。

## 在哪里看是否收到、本轮改了什么

| 想确认什么 | 查看方式 |
| --- | --- |
| dev 还有几个提交等待送测 | 看 **dev** 行的 `↑`，相对本机 `test/main` 计数。 |
| test 还有几个提交等待发布 | 看 **test** 行的 `↑`，相对最近获取的 GitHub `origin/main` 计数。例如 `0↓ 3↑` 表示待发布 3 个提交；文件数可能不同。 |
| test 是否与 dev 是同一版 | 在父目录按下方命令查看两边的提交号。两者一致表示当前开发版本已送达。 |
| 本轮收到了哪些文件、改了几行 | 在 `test` 比较**上次记录的送测提交**与当前 `HEAD`。上次已发布版本与上次送测版本可能不同。 |

```bash
cd "$HOME/code/Auto-Print-Film"
git -C dev log -1 --oneline
git -C test log -1 --oneline
git -C test status --short --branch
```

将下列命令中的 `上次送测提交号` 替换为实际提交号。`--stat` 按文件汇总增删，去掉该选项可逐行查看差异。

```bash
cd "$HOME/code/Auto-Print-Film/test"
git log --oneline 上次送测提交号..HEAD
git diff --stat 上次送测提交号 HEAD
```

## 测试失败与回退

先记下 `test` 的故障提交号、上一次通过的提交号和失败现象，暂停发布。根据目的处理：

| 情况 | 操作 |
| --- | --- |
| 临时复测旧版，需要保留当前故障现场 | 在 `test` 执行 `git worktree add --detach ../compare 上次通过的提交号`，在并列的临时目录 `compare` 复测。该目录需使用合适的测试环境和单独的输出目录。对比结束并保存好结果后，用 `git worktree remove ../compare` 移除临时目录。 |
| 尚未发布，想修复问题或撤回一次普通提交 | 在 `dev` 修复并提交，或在干净的开发工作区执行 `git revert 故障提交号` 生成撤回提交，再用 `git push` 送测。即使错误提交后还有其他提交，也能指定要撤回的那一次；如有冲突，先核对后续修改。 |
| 故障版本已经发布到 GitHub | 同样在 `dev` 修复或生成撤回提交，再送到 `test`。复测通过后从 `test` 发布。原提交和修复记录都保留在历史里。 |

正式修复统一从 `dev` 发起，单独在 `test` 提交修复会导致两边历史分叉。遇到合并提交时，先确认父提交及要保留的变更，再决定撤回方式。需要协助时，可以说“test 的某提交测试失败，请撤回并重新送测，先别上传 GitHub”，或“帮我对比上次通过的版本，保留 test 现场”。

## 配置、认证与换机重建

两个目录是独立的 Git 仓库，各自只用本地 `main`。以下命令用于新机器：假定 `dev` 已检出 `main`，`origin` 已指向项目 GitHub 仓库，测试目录和名为 `test` 的远端尚未创建。

```bash
cd "$HOME/code/Auto-Print-Film/dev"
test_repo="$(realpath -m "$HOME/code/Auto-Print-Film/test")"
git clone --no-local --single-branch --branch main . "$test_repo"
git -C "$test_repo" remote set-url origin "$(git remote get-url origin)"
git -C "$test_repo" remote set-url --push origin "$(git remote get-url --push origin)"
git -C "$test_repo" config receive.denyCurrentBranch updateInstead
git -C "$test_repo" config branch.main.pushRemote origin
git -C "$test_repo" config push.default current
git remote add test "$test_repo"
git fetch test main
git branch --set-upstream-to=test/main main
git config branch.main.pushRemote test
git config push.default current
```

`updateInstead` 让正在检出 `main` 的测试仓库接收推送时一并更新文件。如果送测被拒绝，先在 `test` 执行 `git status`，查看已暂存和未暂存的改动，保存需要保留的内容，恢复干净工作区后再送测。

GitHub CLI 的登录保存在当前系统用户下。本机在 `test` 的仓库级配置中指定 GitHub 凭据助手。换机后可以在 `test` 中按下面的步骤重新认证；`gh` 需已安装并在命令路径中。浏览器里的设备码使用当次登录生成的值。

```bash
cd "$HOME/code/Auto-Print-Film/test"
gh auth login --hostname github.com --git-protocol https --web
git config --local credential.https://github.com.helper "!$(command -v gh) auth git-credential"
git push --dry-run
```

只核验 Git 路径时，在 `dev` 运行 `git push --dry-run` 核对本地目的地，在 `test` 运行同一命令核对 GitHub 目的地。预演不会更新目标分支；检验测试目录是否确实收到了源码，需要在一次实际本地送测后核对两边提交号。

测试目录有独立的 Python 环境。本机解释器位于 `/opt/apf-python/cpython-3.11-linux-x86_64-gnu/bin/python`。换机时用 Python 3.10 或 3.11 在 `test` 下执行 `python -m venv .venv`，再用 `.venv/bin/python -m pip install -r requirements-dev.txt` 安装测试依赖。

### test 显示干净但同步失败

先比较 `dev` 与 `test` 的 `git log -1 --oneline`。提交号相同且 `test` 工作区干净，说明该版已送达，原提交可直接用于验收。再看 VS Code 的「输出 → Git」，按失败的命令和远端定位问题。以 2026-12-11 的一次同步为例，`git push test main:main` 已将 `2ca4112` 送到本机。随后 `test` 对 `origin` 的拉取与推送都报 `gnutls_handshake() failed`，当时到 GitHub 的 HTTPS 握手中断。

在 `test` 重试 `git push --dry-run` 可核对当时的连接及拟推送范围。预演通过后，仍按验收流程决定何时发布。实际发布结果以远端 `main` 的提交号为准。单凭这条 TLS 报错无法定位具体网络环节。

## 本轮决定与验证记录（2026-12-08）

- 开始时试过开发分支配合 `main` 测试工作树，最终选定两个独立本地仓库。开发、送测和修复都可在本机完成，发布沿用现有 GitHub 仓库的 `main`，无需在 GitHub 创建仓库或发起合并。
- 确定在 `dev` 选择文件或行并提交，在 `test` 接收完整提交并验收。讨论过的“在 test 把送测内容展开为未提交修改，再逐项选择并重新提交”方案已搁置。
- 目录迁移后已实际验证本地送测，测试目录的 GitHub CLI 认证和 `git push --dry-run` 也已验证成功。路线验证只覆盖 Git 传递和认证，不代表某一业务版本已通过病例验收。
- 本轮核对时，两边均已收到 `0d2a098 调整开发环境`，`test` 相对本地记录的 `origin/main` 领先 3 个提交。该数字是当时的快照，今后以对应仓库的实时状态为准。
