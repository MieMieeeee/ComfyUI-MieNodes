# ComfyUI-MieNodes

[English](README.md) | [简体中文](README_CN.md)

**ComfyUI-MieNodes** 是一款为 ComfyUI 生态系统设计的插件，提供了一系列实用节点，旨在简化工作流程并提升效率。

---

## 1.6.0 升级说明

- `SaveAny`、`LoadAny` 和 `LoadOrCompute` 使用 Safetensors 和 JSON 元数据。原有 `.pkl` 路径可继续使用。旧 pickle 文件不会被读取，`LoadAny` 返回 fallback 或 None，`LoadOrCompute` 会重新计算并覆盖旧缓存。支持基本类型、列表、元组、字典、常用数值 NumPy 数组和稠密张量。张量在 CPU 上恢复，自定义 Python 类需要先转成这些类型。
- 通用文件操作、批量字幕工具、图像缓存和 Loop 落盘默认可读写 ComfyUI 的 `output` 和 `temp`，`input` 只读。相对路径以 ComfyUI 基目录为准，这三个前缀会映射到实际配置的目录。请使用真实路径，避免链接或目录联接。
- 需要外部硬盘时，在 ComfyUI 基目录下创建 `mie_paths.json`，内容例如 `{"writable_dirs":["D:/MieCache"]}`。目录必须已存在。工作流可读写、删除这些目录内的文件，请只授权专用子目录。
- `DeleteFiles` 只删除文件和空目录。通配符只能用于允许目录下一级或更深子目录中的文件名，建议先用 `mock` 预览。批量字幕工具的扩展名按字面匹配。
- 建议升级到受支持的新版 PyTorch（至少 2.6）。图片和音频缓存只接受标准 torch.save ZIP 归档及本插件生成的分片。


## 工作流

当前支持以下服务：
  - [智谱 ZhiPu](https://www.bigmodel.cn/glm-coding?ic=QCHZLYWEXV) — [标准 Open Platform](https://bigmodel.cn/)（`zhipu` 密钥）+ [编程 / Token Plan](https://www.bigmodel.cn/glm-coding)（`zhipu_code` 密钥）双轨
  - [硅基流动 SiliconFlow](https://cloud.siliconflow.cn/i/PYyJkS9S)（`siliconflow` 密钥）
  - [Kimi 月之暗面](https://platform.moonshot.cn/)（`kimi` 密钥）
  - [DeepSeek](https://platform.deepseek.com/)（`deepseek` 密钥）
  - [Gemini](https://ai.google.dev/gemini) — 支持多模态（图片按 inline_data 转发）（`gemini` 密钥）
  - [Bailian 阿里云百炼](https://bailian.console.aliyun.com/)（`bailian` 密钥）
  - [Bailian 阿里云百炼 Token Plan / 套餐](https://bailian.console.aliyun.com/)（`sk-sp-` 密钥，`bailian_token_plan`）— Credits 计费订阅（个人版，北京地域端点），覆盖 Qwen3.8/3.7 旗舰及 DeepSeek、智谱与多模态系列；续购后密钥会变更
  - [Bailian 阿里云百炼 Coding Plan / 编程订阅](https://bailian.console.aliyun.com/)（`sk-sp-` 密钥，绑定编程端点，`bailian_coding`）— 编程订阅，既含 qwen3-coder 系列也含通用对话模型（qwen3.7-plus、glm-5、MiniMax-M2.5、kimi-k2.5）
  - [MiniMax](https://api.minimaxi.com/) — 标准 Open Platform（`sk-...` 密钥，`minimax_open_platform`）+ [Token Plan / Coding Plan](https://api.minimaxi.com/)（`sk-cp-...` 密钥，`minimax`）双轨
  - [小米 MiMo](https://mimo.mi.com/) — 标准 Open Platform（`sk-...` 密钥，`mimo`）+ [Token Plan / Coding Plan](https://mimo.mi.com/)（`tp-...` 密钥，`mimo_token_plan`）双轨
  - [Ollama](https://ollama.com/)（本地）— `SetOllamaLLMServiceConnector` 接入，不需要 API 密钥（Authorization 头会发送但被服务端忽略），`ollama` config_key（密钥一般留空）
  - 任何 OpenAI 兼容端点可通过 `SetGeneralLLMServiceConnector` 接入（自定义 base URL + 模型，`openai_compatible` 密钥）
  - [火山引擎豆包 Volcano Ark](https://www.volcengine.com/product/doubao)（`doubao` 密钥，模型填 doubao-seed-* 或 ep-* 接入点 ID）
  - [百度千帆 ERNIE](https://cloud.baidu.com/product-qianfan)（`qianfan` 密钥）
  - [讯飞星火 Spark](https://xinghuo.xfyun.cn)（`spark` 密钥，即 APIPassword，走 X2 `/x2/` 端点）
  - [OpenAI](https://platform.openai.com)（`openai` 密钥）
  - [xAI Grok](https://console.x.ai)（`grok` 密钥）
  - [OpenRouter](https://openrouter.ai)（`openrouter` 密钥，一把 key 路由 400+ 厂商模型）
  - [Anthropic Claude](https://console.claude.com)（`anthropic` 密钥，官方 OpenAI 兼容层）
  - [硅基流动 Jev / System One 决策模型](https://jev101.org)（用 `SetSiliconFlowJevLLMServiceConnector` 复用 `siliconflow` 密钥走 `/v1/systemone`；配合 `CallJevDecision` 节点做结构化判断/路由，非聊天模型）
  - [LM Studio](https://lmstudio.ai) 等本地 OpenAI 兼容服务（用「通用 OpenAI 兼容端点」节点，base URL 如 `http://127.0.0.1:1234/v1/chat/completions`）

如果你希望使用其他无法通过 SetGeneralLLMServiceConnector 连接的大语言模型（LLM）服务，请提交 issue 或 pull request 进行反馈。

部分服务商（以智谱、硅基流动为主）会提供免费额度模型。免费名单变动较快，请查看服务商官网获取当前免费的模型，然后把模型 id 填入连接器的 `custom_model` 字段。

### 调用 LLM Service 工作流
![Image](images/CallLLMService.png)

该工作流展示了如何连接到 LLM 服务并基于给定的提示词生成响应，你可以使用任何支持的 LLM 服务。

### Kontext 预设提示词生成工作流

![Image](images/KontextPrompt.png)

该工作流演示了如何加载图片，利用 Florence2 模型生成详细描述，并借助大语言模型自动生成上下文提示词。最终结果通过 `Show Anything` 节点以中英文展示。  
- **图片加载节点**：加载输入图片。
- **Florence2 模型加载与描述节点**：为图片生成详细注释。
- **Set SiliconFlow LLM 服务连接器 & Kontext Prompt Generator**：利用大语言模型生成上下文相关的提示词。
- **Show Anything**：以多语言输出生成结果。

### 检查 LLM 服务连接工作流
![Image](images/CheckLLMServiceConnection.png)

该工作流用于检查 LLM 服务连接状态，并显示结果。

### Kontext 预设添加与移除工作流

![Image](images/AddAndRemoveUserPresets.png)

该工作流演示了如何添加和移除自定义预设。

### 高级提示词生成工作流

![Image](images/PromptGenerator.png)

该工作流主要用于生成富有表现力的提示词，结合 LLM 连接器和高级提示词生成节点实现。  
- **Prompt Generator 提示词生成器**：基于简单的输入（支持非英文），生成细节丰富的创意提示词。
- **Show Anything**：中英文展示生成的描述，实现多语言提示词工程集成。

---

### Bernini 提示词生成器工作流

![Image](images/BerniniPromptGenerator.png)

该工作流把用户输入的提示词送入 [Bernini](https://bernini-ai.github.io/) 任务感知提示词增强器（bytedance/Bernini，Apache 2.0），把改写后的任务化提示词写回工作流。下拉框中支持的 13 种任务类型：

- **t2i / t2v** — 文生图 / 文生视频
- **i2i / i2v** — 图生图（图像编辑）/ 图生视频
- **r2i / r2v** — 主体驱动生图 / 主体驱动生视频（需要主体参考图）
- **ri2i** — 参考图引导图像编辑（源图 + 参考图；MieNodes 扩展任务）
- **v2v / mv2v** — 视频编辑 / 多源视频编辑
- **vi2v** — 视频+参考图编辑
- **rv2v / vrc2v** — 参考图引导视频编辑
- **ads2v** — 视频植入视频

参考图与源视频帧会作为 `image_url` 内容部分转发给大模型，让模型看到它要改写的内容。下拉标签采用双语（code + 中文），中文/英文环境都看得懂。

---
## 当前功能

### 提示词增强功能

本插件提供了一系列用于提示词增强的节点，包括：

1. Kontext预设工作流，结合大语言模型，可根据图片和文本输入自动生成高质量的Kontext提示词，支持添加和移除自己的预设。
2. 高级提示词优化，支持自动翻译与细节丰富，输出更具表现力和创意的内容，适用于各类创作任务。
3. **MiniMax H3 分镜 / Loop 计划节点** — `MiniMaxH3StoryboardGenerator` 输入概念与期望分镜数，生成结构化分镜（叙事节拍、景别、运镜、转场、时长建议）；`MiniMaxH3LoopPromptGenerator` 基于概念与分镜生成 `plan_json`，直连 [ComfyUI-MiniMaxH3-Context-Loop](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop) 的 Production Plan 节点（`plan_json_input`），逐段撰写带链式续写规则与共享 `prompt_prefix` 的 H3 提示词。Loop Plan 节点同时提供统一的 `IMAGE` 批输入端口——把同一根 `LoadImage` 线分别拉进两个节点，节点按 `reference_mode` 自动把图分配到对应上游槽位（i2va 只用第一张；fl2va 1..N 循环；ref2va 每场全部激活）；场景间的切换（如“从图一到图二”/“A→B→A→B”）写在 `user_input` 里。

### 术语表

四个术语都来自上游 [`ComfyUI-MiniMaxH3-Context-Loop`](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop) 项目（`docs/README.md` + `H3_CHAIN_FORMAT_GUIDE.md`），其中 `clip` 是上游真实词汇但不是生成单元名词。

- **Storyboard shot** — 规划单元。`MiniMaxH3StoryboardGenerator` 输出的一条 JSON（`shot_type`、`camera_movement`、`transition_in`、`duration_seconds`、`narrative_beat`、`characters`、`props`、`notes`）。
- **Plan entry**（`plan_json["shots"][i]`）— 执行单元。一条对应一次 Context-Loop 生成。本仓库用 `clip_index` / `clip_count` 枚举（历史命名，保留以维持 diff 稳定）。默认 id 形如 `scene_01`。
- **上游 Scene** — `H3_CHAIN_FORMAT_GUIDE.md` 原文："one planned H3 generation"。每个 plan entry 对应一个 Scene。
- **上游 Segment** — 同源："the delivered media saved for one scene." 落盘：`segments/clip_NNNN.<id>.mp4`。

**词汇说明（非单元）**

- **`prompt_prefix` 不是上游单元。** 六个官方 `example_workflows/` 都没有顶层 `prompt_prefix` 字段；`H3_CHAIN_FORMAT_GUIDE.md` 的 music-video 模板展示了一个，但官方示例选择把同样的身份/风格内容写在每个 shot 的 prompt 里——让每场自包含。在本仓库，`prompt_prefix` 是 `MiniMaxH3LoopPromptGenerator` 引入的扩展字段（让全片风格跨场共享），不是上游计划的术语词。
- **`@`-别名（`@courier_arrival`、`@greenhouse_delivery`）不由本节点生成。** 它们来自上游 Project Asset Carousel / Ref2V Tagged Conditioning。本节点只输出 `<Picture N>` / `<Subject N>`。
- **场景内 `[Shot 1]`** — loop pipeline 的小节开头标记，**不是切镜**。多切镜 `[Shot N] At 00:03.500` 是 H3 模型原生语法，只在 `prompts/h3/system_t2v.txt`（独立 T2V）里；不要混用。
- **MiniMax-H3 模型时长上限** — `MiniMax-AI/MiniMax-H3/README.md`："Output duration | 4–15 seconds"；H3-Max 5–15 秒（platform API）。`MiniMaxH3LoopPromptGenerator` 把每场硬封顶 14 秒。

> `nodes/llm/prompts/h3_loop/` 下的 `shot_*.txt` 文件名是历史命名，指 Scene 级别单元。修改前先同步改 `minimax_h3_loop_prompts.py` 的 `_SHOT_USER_TEMPLATE`。


---

### LoRA 训练标注准备功能

该插件提供以下实用节点，专注于 LoRA 训练流程中的数据集文件管理任务：

1. 批量编辑标注文件（插入/追加/替换操作）。
2. 批量重命名文件，添加前缀并格式化文件编号。
3. 同步图像文件和标注文件，支持自动创建或删除与图像对应的 `.txt` 文件。
4. 批量读取标注文件，支持提取所有文件内容，用于大语言模型的分析或总结。
5. 批量转换图像文件，支持将所有图像文件转换为指定格式（`.jpg` 或 `.png`）。
6. 批量删除具有特定扩展名和可选前缀的文件。
7. 删除目标目录中重复（内容相同）的图像文件。
8. 将任意数据保存为 TOML、JSON 或 TXT 格式的文件。
9. 比较两个文件（TOML或JSON格式）并返回差异。

---

### 通用功能

插件还提供了一些常用的实用节点：

1. 将任意输入内容以字符串形式显示。
2. 从 huggingface、hf-mirror，github 或者任意地址下载文件到 models 目录。

---

### 资产库功能

一套可复用的角色与场景磁盘库，把跨镜头要重复使用的材料存下来：

1. **Save / Load / List Character Asset** — 角色资产是名字、一句人物描述、一句音色描述、恰好一张定妆图和一段音色样本（`characters/<名字>/character.json` + `portrait.png` + `voice_sample.wav`）。`Load` 返回名字、音色和人物描述（`STRING`）、定妆图（`IMAGE`）和音色样本（`AUDIO`）。两个 text 字段都是**英文、原样注入**，不过任何翻译——改角色就是改文件，不用重跑模型。手工放进一个 `voice_sample.mp3` 也可以（用 `soundfile` 解码）；但 `.wav` 和 `.mp3` 同时存在会报错。
1b. **Load Asset Batch** — 一次读多个资产（角色和场景混装），把图片按顺序拼成一个 `IMAGE` 批次，另出一个 `roster_json` 记录哪个资产占哪个槽位、是什么类型（`character` / `scene`）。缺任何一个就报错而不是跳过——跳过会让后面所有槽位整体错位；同名同时存在角色和场景也会报错。
2. **Save / Load / List Scene Asset** — 场景资产是名字、一句手写英文描述和一张场景图（`scenes/<名字>/scene.json` + `scene.png`）。`Load` 返回名字和描述（`STRING`）与场景图（`IMAGE`）。场景是「角色减去音色」：同一套图 + 手写描述的形状，锚定「故事发生在哪里」。
3. `library_dir` 必须是**插件目录之外的绝对路径** —— 插件目录在部署时会被镜像同步，写在里面的库文件会被删掉。空串、相对路径、插件目录内的路径都会被拒绝。
4. 同名保存就是**覆盖**（`status` 输出区分 `created` 和 `overwritten`）；仅大小写不同的名字视为同一份资产，磁盘上保留最先创建时的拼写。
5. `Save Character Asset` 返回的定妆图是从落盘的 PNG 读回的，是输入经过 8-bit 量化后的版本（相差不超过 `1/255`）——也就是之后 `Load Character Asset` 会给出的那张图。

6. **作为数据喂给 H3 提示词生成器。** `MiniMaxH3LoopPromptGeneratorV2` 有个 `asset_roster` 输入，接 `Load Asset Batch` 的 `roster_json`。进了花名册的槽位**完全跳过视觉打标**——名字 / 长相 / 音色 / 故事发生在哪里都不再从散文里推断。场景槽位锚定环境（manifest role 为 `environment`，不占 `<Subject N>`）。输出的 `plan_json` 与 V1 逐字节同格式。

7. **简化资产模型 + 生成器插座接线。** 角色 = 一张图（可为三视图）+ 一句图片描述 + 一段音频 + 一句声音描述；场景 = 一张图 + 一句图片描述（旧多图多音频节点已移除）。每个 Load 节点有一根 `asset` 输出线——一根线携带完整资产包——`Loop Prompt Generator V2` 的 `character_1..9` / `scene_1..9` 就是接这些线的插座（自动增长），新增的 `images` 输出直供视频链。库位置每台机器固定 生成器的第 5 个输出 `assets` 接 `Asset → Slots`，它把生成提示词所用的那批图片和音频拆成编号明确的 `picture_1..9` 和 `audio_1..3`——按序接 `ref_image_N` / `ref_audio_N`，对齐由构造保证。（$MIE_ASSET_LIBRARY，否则插件目录内的 `asset_library/` 子文件夹——同步脚本不复制不删它、git 忽略它；没有路径输入框，📂 按钮打开文件夹；旧的 ~/mie_asset_library 首次使用自动搬入）。资产携带 1–8 张同尺寸图和（角色）0–8 条音频，每条音频独立 `audio_N` 插座；保存节点覆盖时自动回填并标「将覆盖」，插座不接则磁盘媒体逐字节保留；`Load Asset Batch` 是完整肖像（3:4 不裁剪）选择器 + 可拖动槽位条。旧格式库自动兼容。

8. **库目录每台机器固定，不用手填。** 默认 `$MIE_ASSET_LIBRARY`，未设则 `~/mie_asset_library`；widget 已隐藏，节点上的 📁 按钮可查看/编辑。

完整说明见 [`docs/ASSET_LIBRARY_GUIDE.md`](docs/ASSET_LIBRARY_GUIDE.md)。

---

## 节点功能

### **BatchRenameFiles**
**功能说明：** 批量重命名文件，添加前缀和编号。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `file_extension` (str): 要操作的文件扩展名，例如 `.jpg`、`.txt`。
- `numbering_format` (str): 编号格式，例如 `###` 表示三位数字。
- `update_caption_as_well` (bool): 是否同时重命名具有相同名称的 `.txt` 文件。
- `prefix` (str, optional): 文件名前缀（可选）。

![Image](images/BatchRenameFiles.png)

---

### **BatchDeleteFiles**
**功能说明：** 批量删除符合指定扩展名和前缀的文件。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `file_extension` (str): 要删除的文件扩展名，例如 `.jpg`、`.txt`。
- `prefix` (str, optional): 文件名前缀过滤条件（可选）。

![Image](images/BatchDeleteFiles.png)

之前：
![Image](images/BatchDeleteFiles-1.png)

之后：
![Image](images/BatchDeleteFiles-2.png)

---

### **BatchEditTextFiles**
**功能说明：** 对文本文件执行操作（插入、追加、替换或删除）。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `operation` (str): 操作类型（`insert`、`append`、`replace`、`remove`）。
- `file_extension` (str, optional): 要操作的文件扩展名，例如 `.txt`。
- `target_text` (str, optional): 替换或删除的目标文本（仅用于替换或删除操作）。
- `new_text` (str, optional): 要插入、追加或替换的新内容。

![Image](images/BatchEditTextFiles.png)

之前：
![Image](images/BatchEditTextFiles-1.png)

之后：
![Image](images/BatchEditTextFiles-2.png)

---

### **BatchSyncImageCaptionFiles**
**功能说明：** 为目录中的图像文件添加标注文件（同名 `.txt` 文件）。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `caption_content` (str): 写入标注文件的内容，例如 `"nazha,"`。

![Image](images/BatchSyncImageCaptionFiles.png)

之前：
![Image](images/BatchSyncImageCaptionFiles-1.png)

之后：
![Image](images/BatchSyncImageCaptionFiles-2.png)

---

### **SummaryTextFiles**
**功能说明：** 摘要生成当前目录下所有文本文件的数据内容。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `add_separator` (bool): 是否在文件内容之间添加分隔符。
- `save_to_file` (bool): 是否将摘要保存到文件中。
- `file_extension` (str, optional): 要操作的文件扩展名，例如 `.txt`。
- `summary_file_name` (str, optional): 保存摘要的文件名（可选）。

![Image](images/SummaryTextFiles.png)

---

### **BatchConvertImageFiles**
**功能说明：** 将指定目录中的所有图像文件转换为目标格式。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `target_format` (str): 目标图像格式（`jpg` 或 `png`）。
- `save_original` (bool): 是否保留原始文件。

![Image](images/BatchConvertImageFiles.png)

之前：
![Image](images/BatchConvertImageFiles-1.png)

之后：
![Image](images/BatchConvertImageFiles-2.png)

---

### **DedupImageFiles**
**功能说明：** 删除指定目录中的重复图像文件。<br>
**参数说明：**
- `directory` (str): 目录路径。
- `max_distance_threshold` (int): 最大 Hamming 距离阈值，用于判断图像是否重复。

![Image](images/DedupImageFiles.png)

之前：
![Image](images/DedupImageFiles-1.png)

之后：
![Image](images/DedupImageFiles-2.png)

---

### **ShowAnythingMie**
**功能说明：** 将输入内容以字符串形式打印输出。<br>
**参数说明：**
- `anything` (*): 输入的任意内容。

---

### **SaveAnythingAsFile**
**功能说明：** 将数据保存为 TOML、JSON 或 TXT 格式的文件。<br>
**参数说明：**
- `data` (\*): 要保存的数据。
- `directory` (str): 保存文件的目录。
- `file_name` (str): 输出文件的名称。
- `save_format` (str): 保存数据的格式（"json"、"toml" 或 "txt"）。

---

### **CompareFiles**
**功能说明：** 比较两个文件并返回差异。<br>
**参数说明：**
- `file1_path` (str): 第一个文件的路径。
- `file2_path` (str): 第二个文件的路径。
- `file_format` (str): 文件的格式（"json" 或 "toml"）。

![Image](images/CompareFiles.png)
---

### **StringFormat**（字符串格式化）
**功能说明：** 按 Python `str.format` 风格把模板和多个值拼成字符串，输入槽位数量可自动增长（仿 Bernini Conditioning 节点的体验）。
**参数说明：**
- `template` (str)：格式模板，支持 `{0}`、`{1}` 等位置占位符和标准格式说明符（如 `{0:>5}`、`{0:.2f}`），需要输出字面量 `{` 或 `}` 时分别写作 `{{` / `}}`。
- `value_0` ... `value_15` (str, optional)：按位置传入的值，每个槽位一个。节点拖出时默认显示前 2 个槽位（`value_0`、`value_1`），每当最后一个可见槽位被接入连线，JS 扩展会自动追加下一个槽位，最多到 16 个。未连接的槽位按空字符串处理。
**输出说明：**
- `result` (str)：格式化后的字符串。模板语法错误时会记录诊断日志并原样返回模板，便于在工作流中直接看到。
**示例：** 模板 `"{0} + {1} = {2}"` 配合 `value_0="1"`、`value_1="2"`、`value_2="3"`，输出 `"1 + 2 = 3"`。

### **StringHash**（字符串哈希）  
**功能说明：** 把 STRING 哈希成短 hex 摘要，用于 cache key 文件名。是 ImageHash|Mie 的搭档——当输入已经是 STRING 时（比如 SAM3 提示词）用它，hash 后的字符串短、确定、不含文件名不安全字符（空格、斜杠）。  
**参数说明：**  
- `text` (str, required)：要哈希的字符串。None / 空字符串会返回常量哨兵（`"0" * length`），所以未连接的输入仍然能产出合法的文件名组件，不会崩溃。  
- `length` (int, optional)：保留的 hex 字符数。默认 12，范围 [4, 64]。范围外的值会被截断到边界。  
**输出说明：**  
- `hash` (str)：小写 hex，`sha256(text.encode("utf-8"))[:length]`。  
**示例：** `text="human"`（默认 length 12）返回 `"79a5478768d2"`。  

---

### **ModelDownloader**
**功能说明：** 从 Hugging Face、hf-mirror、GitHub 或其他来源下载文件到 models 目录。<br>
**参数说明：**
- `url` (str): 要下载的文件的 URL。
- `save_path` (str): 保存下载文件的路径。
- `override` (bool): 是否覆盖已存在的文件。
- `use_hf_mirror` (bool): 是否使用 Hugging Face 镜像 URL。
- `rename_to` (str, optional): 下载文件的新名称（可选）。
- `hf_token` (str, optional): Hugging Face 认证令牌（可选）。
- `trigger_signal` (\*, optional): 触发下载的信号（可选）。

![Image](images/downloader.png)

---

### LLM 配置文件（`mie_llm_keys.json`）

每个 `Set*LLMServiceConnector` 节点都可以从本地 JSON 文件里拿密钥，而不必手工填到节点的 `api_token` 输入框里。把 [mie_llm_keys.json.example](mie_llm_keys.json.example) 复制成 `mie_llm_keys.json` 放到本 README 同目录，只填你要用的服务，不用的留空即可。该文件由 `core.utils.load_plugin_config` 读取，项目里 **不会** 提交，所以每个安装 / clone 都能各自保留自己的密钥。

每个连接器的 `config_key` 默认值与示例文件里的 JSON 键名一致。默认不动就读对应的条目；也可以在节点上改成其它键名，从同一个文件里读另一个条目。

#### 该选哪个连接器 / 密钥槽位？

各家密钥前缀会撞车（`sk-` 被百炼按量计费、MiniMax 开放平台、MiMo 开放平台、DeepSeek、Kimi、硅基流动共用；`sk-sp-` 被百炼 Token Plan、百炼 Coding Plan、硅基流动 Coding Plan 共用），而且不少平台还有各自的订阅制层级，端点和密钥都不一样。**[docs/LLM_SERVICE_SELECTION_GUIDE.md](docs/LLM_SERVICE_SELECTION_GUIDE.md)** 就是用来解决这些的：密钥前缀 → 连接器对照表、按服务商/场景选型表、端点清单、各连接器当前可选模型，以及常见坑（层级混用导致的 401、已下线模型名、部分厂商锁死采样参数等）。

这份文件是按「给 AI 读的说明书」写的，所以有两种用法：

- **让 AI 帮你填配置** —— 把该文件喂给你的 AI 助手（粘贴进对话，或加入 system prompt / agent 指令），然后描述你的密钥或服务商，比如「我有一个阿里云百炼的 `sk-sp-` 密钥，买的是 Coding Plan」「我想用最便宜且能读图的模型」。指南会引导它走决策树、选出正确的 `Set*LLMServiceConnector`、把密钥放进 `mie_llm_keys.json` 对应的槽位，并提醒你层级选错的坑。
- **自己查** —— §2 是「密钥前缀 → 连接器」的速查表，§5 列出每个下拉框当前可用的模型 id。

两者必须与代码同步：`services/llm.py` 是唯一事实来源，任何连接器、端点、下拉框变动都要同步更新这份指南。

| `config_key`（默认） | 连接器 | 服务商 / 资质 | 密钥格式示例 |
| --- | --- | --- | --- |
| `openai_compatible` | `SetGeneralLLMServiceConnector` | 任意 OpenAI 兼容端点（自定义 base URL） | 随服务商 |
| `siliconflow` | `SetSiliconFlowLLMServiceConnector` | [硅基流动 SiliconFlow](https://cloud.siliconflow.cn/i/PYyJkS9S) | `sk-...` |
| `zhipu` | `SetZhiPuLLMServiceConnector` | [智谱 ZhiPu Open Platform](https://bigmodel.cn/) | `... .xxx` |
| `zhipu_code` | `SetZhiPuCodeLLMServiceConnector` | [智谱 ZhiPu Coding / Token Plan](https://www.bigmodel.cn/glm-coding) | `... .xxx` |
| `kimi` | `SetKimiLLMServiceConnector` | [Kimi 月之暗面](https://platform.moonshot.cn/) | `sk-...` |
| `deepseek` | `SetDeepSeekLLMServiceConnector` | [DeepSeek](https://platform.deepseek.com/) | `sk-...` |
| `minimax_open_platform` | `SetMiniMaxLLMServiceConnector` | [MiniMax Open Platform](https://api.minimaxi.com/) | `eyJ...`（JWT） |
| `minimax` | `SetMiniMaxTokenPlanLLMServiceConnector` | MiniMax Token Plan / Coding Plan | `sk-cp-...` |
| `mimo` | `SetMiMoLLMServiceConnector` | [小米 MiMo Open Platform](https://mimo.mi.com/) | `sk-...` |
| `mimo_token_plan` | `SetMiMoTokenPlanLLMServiceConnector` | 小米 MiMo Token Plan / Coding Plan | `tp-...` |
| `gemini` | `SetGeminiLLMServiceConnector` | [Google Gemini](https://ai.google.dev/gemini) | `AIza...` |
| `bailian` | `SetBailianLLMServiceConnector` | [Bailian 阿里云百炼](https://bailian.console.aliyun.com/) | `sk-...` |
| `bailian_token_plan` | `SetBailianTokenPlanLLMServiceConnector` | 百炼 Token Plan / 套餐（个人版，北京地域） | `sk-sp-...` |
| `bailian_coding` | `SetBailianCodingPlanLLMServiceConnector` | 百炼 Coding Plan / 编程订阅 | `sk-sp-...`（编程端点） |
| `ollama` | `SetOllamaLLMServiceConnector` | [Ollama](https://ollama.com/)（本地） | 不需要（占位符 `ollama`） |
| `doubao` | `SetDoubaoLLMServiceConnector` | [火山引擎豆包 Volcano Ark](https://www.volcengine.com/product/doubao) | 方舟 API Key |
| `qianfan` | `SetQianfanLLMServiceConnector` | [百度千帆 ERNIE](https://cloud.baidu.com/product-qianfan) | 千帆 API Key |
| `spark` | `SetSparkLLMServiceConnector` | [讯飞星火 Spark](https://xinghuo.xfyun.cn) | APIPassword |
| `openai` | `SetOpenAILLMServiceConnector` | [OpenAI](https://platform.openai.com) | `sk-...` |
| `grok` | `SetGrokLLMServiceConnector` | [xAI Grok](https://console.x.ai) | `xai-...` |
| `openrouter` | `SetOpenRouterLLMServiceConnector` | [OpenRouter](https://openrouter.ai) | `sk-or-...` |
| `anthropic` | `SetClaudeLLMServiceConnector` | [Anthropic Claude](https://console.claude.com) | `sk-ant-...` |

**解析规则**（与 `core.utils.resolve_token` 一致）：

1. 连接器从 `config_file` 指定的路径读取 JSON（默认：插件根目录下的 `mie_llm_keys.json`，与本 README 同目录）。
2. 按 `config_key` 查找对应条目（默认值见上表），也可以在节点上改成其它键名。
3. `prefer_local_config=True`（默认）时，JSON 文件里的值优先；只有当文件不存在或条目为空时才会用节点 `api_token` 输入框里的值。切到 `False` 则让节点输入框优先——适合在文件里保留个占位符，但按工作流个别覆盖密钥的场景。

想用另一个配置文件（比如团队公用、存在插件外部的那种），把节点上的 `config_file` 改成它的绝对路径即可。

### **SetOllamaLLMServiceConnector**（本地 Ollama）
**功能：** 通过 Ollama 自带的 OpenAI 兼容 `/v1/chat/completions` 端点（Ollama 0.3+）接入本地运行的 [Ollama](https://ollama.com/) 实例。Ollama **不需要** API 密钥——`Authorization: Bearer ...` 头会发送但被服务端忽略，因此 `api_token` 字段留空（或随便填一个）即可。
**参数：**
- `host`（str）：Ollama 服务器的 bare URL，默认 `http://127.0.0.1:11434`。常见用法：
  - `http://127.0.0.1:11434`（默认，本地安装）
  - `http://192.168.x.x:11434`（局域网主机跑 Ollama，服务端设了 `OLLAMA_HOST=0.0.0.0`）
  - `http://host.docker.internal:11434`（Ollama 跑在 Docker 里，从同宿主的其他容器访问）
- `model`（str）：本地已装的 Ollama 模型名，自由文本——填你已有的名字即可（`qwen2.5`、`llama3.2`、`deepseek-r1`、`llava`、`qwen2.5vl:7b` 等）。需要新模型就在 Ollama 主机上 `ollama pull <name>`。留空会回退到 `qwen2.5`。
- `api_token`（str, optional）：占位字段，Ollama 会忽略填入值；只有用反代鉴权时才需要真填。
- `config_file` / `config_key` / `prefer_local_config`：标准配置项（默认 `config_key=ollama` 与示例 JSON 对齐）。
- `timeout`（int, optional，默认 60 秒）：单次请求的 HTTP 超时。拉了大模型、首次加载到显存耗时较长时，可调高到 120-180 秒。基类会在超时后重试，但把单次超时调大可以避免首次调用白白浪费一次重试。

**备注：**
- 视觉模型（llava、llama3.2-vision、qwen2.5vl、gemma3 等）走 OpenAI 兼容层即可：把 `IMAGE` 输入接到下游 `CallLLMService` 节点。
- 推理模型（deepseek-r1、qwen3）会输出 `<think>...</think>` 推理链；基类会自动剥掉。
- Ollama 层的 `num_ctx` / `keep_alive` / 自定义 Modelfile 这些旋钮在 OpenAI 兼容端点上不暴露，请在 Ollama 主机上用 Modelfile 配置。
- 流式、JSON 模式、tools、seed 在 Ollama OpenAI 兼容层都支持；连接器保持非流式以与其它 `Set*LLMServiceConnector` 一致。

### **SetMiniMaxLLMServiceConnector**（标准版，非 token plan）
**功能：** 用标准 `eyJ...`（JWT）密钥接入 MiniMax Open Platform。
**参数：**
- `api_token`（str）：API 密钥，留空时使用 `mie_llm_keys.json` 里的 `minimax_open_platform` 条目。
- `model_select`：`MiniMax-M2.7`（默认）/ `MiniMax-M2.7-highspeed` / `MiniMax-M2.5` / `MiniMax-M2.5-highspeed` / `Custom`。
- `config_file` / `config_key` / `prefer_local_config`：标准配置项。

### **SetMiniMaxTokenPlanLLMServiceConnector**（Token Plan）
**功能：** 用 `sk-cp-...` 密钥接入 MiniMax Token Plan / 编程包端点。
**参数：**
- `api_token`（str）：Token Plan 密钥，留空时使用 `mie_llm_keys.json` 里的 `minimax` 条目。
- `model_select`：`MiniMax-M3.1-Flash`（默认）/ `MiniMax-M3` / `Custom`。`-Preview` 名称已在上游退役（旧名请求由正式版承接），M2 系列已退出该计划的模型清单（2026-11-22）。
- `config_file` / `config_key` / `prefer_local_config`：标准配置项。

MiniMax 连接器在请求前会做一次 image_detail 清洗，把 `detail: "auto"` 从 `image_url` 中去掉——MiniMax API 拒绝该值（HTTP 400）。其他 OpenAI 兼容服务（SiliconFlow、智谱、Kimi 等）不受影响。

### **SetMiMoLLMServiceConnector**（标准版，非 token plan）
**功能：** 用标准 `sk-...` API 密钥接入小米 MiMo Open Platform（`https://api.xiaomimimo.com/v1`）。
**参数：**
- `api_token`（str）：API 密钥，留空时使用 `mie_llm_keys.json` 里的 `mimo` 条目。
- `model_select`：`mimo-v2.5-pro`（默认，Pro / 深度思考，1M 上下文，128K 输出）／`mimo-v2.5`（Omni / 全模态，1M 上下文）／`mimo-v2-omni`（Omni，256K 上下文）／`mimo-v2-flash`（Flash / 低成本，256K 上下文）／`mimo-v2-pro`（Pro，旧版）／`Custom`。
- `config_file` / `config_key` / `prefer_local_config`：标准配置项。

### **SetMiMoTokenPlanLLMServiceConnector**（Token Plan）
**功能：** 用 `tp-...` API 密钥接入 MiMo Token Plan / 编程包端点（`https://token-plan-cn.xiaomimimo.com/v1`）。Token Plan 是固定费用的订阅制，base URL 、计费方式都与标准版独立；可用模型列表与标准版共享。
**参数：**
- `api_token`（str）：Token Plan 密钥，留空时使用 `mie_llm_keys.json` 里的 `mimo_token_plan` 条目。
- `model_select`：同标准版，默认 `mimo-v2.5-pro`。
- `config_file` / `config_key` / `prefer_local_config`：标准配置项。

MiMo 连接器发送的是 OpenAI 兼容端点 `/v1/chat/completions`，但参数使用 `max_completion_tokens`（非旧版 `max_tokens`），并从 payload 中去掉 `top_k` / `n` / `response_format`（MiMo 文档仍未出现这些字段，发送往往会 400）。默认参数：`temperature=1.0`、`top_p=0.95`。image_detail 清洗与 MiniMax 一致：去除 `detail: "auto"`，明确传入的 `low` / `high` 会保留。

### **BerniniPromptGenerator**
**功能：** 用 Bernini 任务感知系统提示词改写用户提示词。可选地把源媒体（1 张源图或一批源视频帧）、0+ 张图像参考以及 0+ 张视频参考帧一起转给 LLM，让模型看到改写对象。
**参数：**
- `llm_service_connector`（`LLMServiceConnector`）：上面任一连接器。
- `task_type`：13 种任务之一（下拉显示 `code - 中文`），默认 `t2i - 文生图`。`ri2i (扩展)` 是 MieNodes 扩展任务。
- `user_prompt`（str）：原始提示词。
- `source`（`IMAGE`，可选）：被操作的对象。图源任务（`i2i` / `ri2i` / `i2v`）传 1 张图；视频源任务（`v2v` / `mv2v` / `vi2v` / `rv2v` / `vrc2v` / `ads2v`）传一批视频帧；`r2i` / `r2v` 不用此参数。
- `reference_images`（`IMAGE`，可选）：0+ 张图像参考。`r2i` / `r2v` 传主体图；`ri2i` / `vi2v` / `rv2v` / `vrc2v` 传引导素材；`i2v` 无 source 时可作为铆点回退。
- `reference_video`（`IMAGE`，可选）：0+ 视频参考帧。`ads2v` 用以插入广告视频；`vrc2v` 用以提供参考视频内容。全部转发，LLM 自己选择相关帧。
- `video_frames`（int，1-16）：当任务把 `source` 当视频帧处理时，采样并转发的帧数（图源任务忽略此参数）。默认 3。
- `image_detail`（`auto` / `low` / `high`）：OpenAI 风格的图片细节参数。
- `temperature` / `top_p` / `max_tokens`：标准采样参数。

路由细节：
- `t2i`、`t2v` 使用专用中文系统提示词（`T2I_A14B_EN_SYS_PROMPT`、`T2V_A14B_EN_SYS_PROMPT`）。
- 其余 11 个任务使用 `bernini_prompts.SYSTEM_PROMPTS` 里的任务系统提示词，并通过对应的 `*_TEMPLATE` 路由参考素材。
- `r2i`、`r2v`、`rv2v`、`vrc2v`、`ri2i` 输出 JSON 模式（`{"rewritten_text": "..."}`），节点解析 JSON 后只返回内层字符串。

---
## 未来计划

ComfyUI-MieNodes 插件正在积极开发中，未来将进一步扩展功能。规划中的新功能包括：

- 自动生成图像的逆向标注（Reverse Caption）。
- 支持复杂的节点链路配置，以提升数据流集成能力。

由于作者同时是一名内容创作者，未来还将根据视频创作需求，陆续添加众多实用工具。敬请期待更多更新！

---

## 联系方式

- **B站**: [@黎黎原上咩](https://space.bilibili.com/449342345)
- **YouTube**: [@SweetValberry](https://www.youtube.com/@SweetValberry)


---

## 致谢

本项目的部分功能借鉴了以下开源项目的工作（部分为直接复刻），在此向原作者与贡献者表示衷心的感谢。

- **[Bernini](https://bernini-ai.github.io/)**（作者：ByteDance Bernini 团队 — 陈辰辰、刘俊逸、李磊、池路、孙明珍、李卓颖、付毅、郭若愚、吴易恒、白鸽、袁泽寰）。
  本项目中 `BerniniPromptGenerator` 节点（实现见 [`nodes/llm/bernini_prompts.py`](nodes/llm/bernini_prompts.py) 与 [`nodes/llm/bernini_prompt_generator.py`](nodes/llm/bernini_prompt_generator.py)）所沿用的 12 套任务感知系统提示词与用户模板是上游 [bytedance/Bernini](https://github.com/bytedance/Bernini) 提示词库（Apache 2.0）的逐字复刻；任务路由逻辑是该仓库 `bernini.prompt_enhancer.PromptEnhancer` 的 ComfyUI 友好移植版本。感谢 Bernini 团队为多模态生成提示词工程公开的资产与实现参考。

- **[rgthree-comfy](https://github.com/rgthree/rgthree-comfy)**（作者：[@rgthree](https://github.com/rgthree)）
  本项目的 SimpleText 与 RichText 画布标注节点（实现见 [js/textNodes.js](js/textNodes.js) 与 [
odes/common/text_nodes.py](nodes/common/text_nodes.py)）是 rgthree Label 节点的直接复刻：透明的 LiteGraph 外壳、LGraphCanvas.prototype.drawNode 的劫持包装、Canvas 
oundRect / draw(ctx) 渲染流程、以及 Python 端 no-op 的 INPUT_TYPES / 
oop 壳层均沿用了 rgthree 的实现思路；RichText 在同一思路之上额外叠加了 DOM widget 以渲染经过清理的 Markdown。感谢 rgthree 提供了清晰、可学习的参考实现，也感谢其长期以来为 ComfyUI 节点生态所做出的贡献。
