# 团队协作规范（CONTRIBUTING）

本文档面向团队所有成员，尤其是第一次使用 Git/GitHub 的同学。目标：保护 `main` 稳定版本，避免覆盖他人代码，保证每个人都能独立配置自己的电脑环境。

## 1. 基本原则

1. **不要直接向远程 `main` 推送**；所有开发在功能分支完成，通过 Pull Request 合并。
2. 不要使用 `git push --force`、`git reset --hard`、`git rebase` 重写共享历史。
3. 不要提交数据集、视频、图片、实验结果、Python 环境、压缩包、`.exe` 构建产物、`local_settings.json`、Token 或密码。
4. 不要修改 `POS_45/POS_D2/` 中的原始算法，除非任务明确要求并经过团队评审；路径问题用配置解决，不改算法公式。
5. 修改文件前先用 `git status` 查看工作区，提交前用 `git diff` 检查改动。
6. 提交时明确写出文件名/路径，避免盲目使用 `git add .` 把无关文件带进版本库。
7. 不要提交别人的本地配置文件或个人 IDE 配置。

## 2. 分支约定

| 分支 | 用途 |
|---|---|
| `main` | 稳定可运行版本，只通过 Pull Request 更新 |
| `feature/pos-d2-physiology` | 生理信号检测模块集成分支（当前本次提交） |
| `feature/algorithm` | 核心算法开发 |
| `feature/ui` | 可视化平台界面开发 |
| `feature/wrist` | 手环接口开发 |
| `feature/fatigue` | 疲劳检测模型/特征开发 |

分支名使用 `feature/` 前缀和简短英文说明；修复 bug 可用 `fix/问题说明`。

## 3. 第一次使用

安装 Git 和 GitHub Desktop（或使用命令行），配置 Git 身份：

```powershell
git config --global user.name "你的名字或 GitHub 用户名"
git config --global user.email "你的 GitHub 邮箱"
```

克隆团队仓库：

```powershell
git clone https://github.com/wxc-1314-ops/wxc-HFUT.git
cd wxc-HFUT
```

进入仓库后尽快复制本地配置模板（该文件不会被提交）：

```powershell
Copy-Item local_settings.example.json local_settings.json
```

按自己的电脑填写 `local_settings.json`，详见 [docs/环境配置说明.md](docs/环境配置说明.md)。

## 4. 日常开发流程

### 4.1 开始前同步主分支

```powershell
git switch main
git pull origin main
```

### 4.2 创建自己的功能分支

```powershell
git switch -c feature/简短英文说明
```

例如：

```powershell
git switch -c feature/ui-roi-color
```

不要直接在已有的共享功能分支上随意改写他人提交。

### 4.3 修改和验证

- 小步修改，保持能运行；
- 按 README 的启动方式运行测试；
- 检查 `git diff` 和 `git status`；
- 不提交 `local_settings.json`、`rppg_env/`、`数据集/`、`results/`、`.exe`、日志、缓存。

### 4.4 添加并提交文件

```powershell
git status
git add POS_D2_Panel/studio.py docs/POS_D2_使用说明.md
git diff --cached
git commit -m "feat: 说明本次改动"
```

提交信息建议使用以下前缀：

- `feat: 新功能`
- `fix: 修复问题`
- `docs: 文档`
- `refactor: 重构`
- `test: 测试`
- `chore: 构建、配置或整理`

### 4.5 推送到自己的功能分支

```powershell
git push -u origin feature/简短英文说明
```

### 4.6 创建 Pull Request

1. 打开 GitHub 仓库页面；
2. 点击 Compare & pull request；
3. 标题写清改动，例如：

```text
feat: 集成 POS_D2 非接触式生理信号检测及手环对比平台
```

4. 描述中写：改动目的、涉及文件、测试结果、未完成的验证；
5. 请求至少一位队友 Review；
6. **不要自行合并**，等待团队审核。

## 5. 同步功能分支与主分支

如果 `main` 已有新提交，先同步到自己的功能分支：

```powershell
git fetch origin
git switch feature/你的分支
git merge origin/main
```

也可以使用 `git pull origin main`。推荐初学者使用 merge，不要使用会改写共享历史的 rebase/force push。

## 6. 合并冲突处理

当 Git 提示冲突时：

1. 运行 `git status` 查看冲突文件；
2. 用 VS Code/PyCharm 打开冲突文件：文件中会出现特殊的分隔标记行，一组是当前分支内容，另一组是从 `origin/main` 合并进来的内容；
3. 与对应模块负责人确认要保留的代码，手工合并成一份正确内容；
4. 删除所有特殊分隔标记，只保留最终要提交的代码；
5. 运行测试；
6. 保存文件后：

```powershell
git add 冲突文件路径
git commit
```

7. 再推送到功能分支：

```powershell
git push
```

如果不确定如何合并，先把冲突文件发到群里讨论，不要随意选择“全部覆盖”。**不要用 `git merge --abort` 之外的危险命令清除他人工作。**

## 7. 更新自己的分支

每天开始工作前：

```powershell
git fetch origin
git switch feature/你的分支
git pull origin main
```

如果希望从 Pull Request 更新的远程功能分支继续：

```powershell
git pull origin feature/pos-d2-physiology
```

## 8. Review 与合并

- 审查重点：是否修改原始算法、是否引入硬编码个人路径、是否提交敏感数据、是否影响队友模块；
- 至少一人审查通过后再合并；
- 合并后由维护者更新并通知团队；
- 合并后其他成员记得同步 `main`。

## 9. 隐私与数据安全

禁止提交：

- 原始视频、人脸图像、实验对象信息；
- 数据集、环境、大型模型权重；
- 历史实验结果、Excel、CSV、NPY、曲线图；
- `.exe` 等编译产物（包括 `PulseStudio-v5.exe`、`PulseLink.exe`）；
- `local_settings.json`、`.env`、Token、API Key、密码、私钥；
- 与项目无关的旧版 `D2_Studio`、`D3_Studio` 等目录。

`.gitignore` 只是辅助，提交前仍需人工检查 `git diff --cached` 和 `git status`。如果误提交了敏感信息，立刻通知团队，不要继续推送或公开；由维护者评估是否需要清理历史。

## 10. 常用命令速查

```powershell
git status                               # 工作区状态
git branch -a                            # 本地/远程分支
git switch main                          # 切换主分支
git switch -c feature/xxx                # 新建功能分支
git pull origin main                     # 同步主分支
git fetch origin                         # 获取远程更新
git add 文件路径                         # 添加指定文件
git diff --cached                        # 查看暂存改动
git commit -m "feat: 说明"               # 提交
git push -u origin feature/xxx           # 推送功能分支
git log --oneline -10                    # 最近提交
```

## 11. 提交前自检清单

- [ ] 只修改了本次任务相关的文件；
- [ ] 没有修改 `POS_45/POS_D2` 原始算法，或修改已获得明确授权并经过评审；
- [ ] 没有提交数据集、环境、结果、图片、压缩包、可执行文件；
- [ ] 没有提交 `local_settings.json` 或个人 IDE 配置；
- [ ] 没有个人绝对路径写死在源码中；
- [ ] 测试已运行并记录结果；未测试的部分写清楚；
- [ ] Pull Request 标题和描述完整，已请队友审查。
