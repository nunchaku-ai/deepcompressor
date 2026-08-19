---
name: add-model-plugin
description: 给 deepcompressor 接入一个新的扩散模型（写 diffusion plugin）。当需要让一个新的 DiT / 视频模型能被量化、能在 graph viewer 里看到量化分组时使用。涵盖 layout 怎么写、怎么验证覆盖率、以及几类 plugin 表达不出来的已知缺口。
---

# 接入一个新扩散模型

`docs/adding_a_new_model.md` 是**契约参考**（有哪些钩子、各自什么语义）。这份是**操作流程**：按什么顺序做、怎么验证、以及前人踩过的坑。

核心原则：**模型知识只放在 plugin 里**。不要往 `nn/struct.py` 加模型类型分支。如果 plugin 表达不了某件事，那是 layout 的表达面缺了字段，应该补字段而不是绕过去。

## 1. 先摸清楚，别急着下权重

```bash
# 模型类在不在已装的 diffusers 里？在的话根本不用下权重
python -c "from diffusers.models import XxxTransformer3DModel as M; print(M.__module__)"
```

config 里的 `_diffusers_version` 比本地版本低，多半就已经有了（MiniMax-H3 就是这样）。

**拓扑和 shape 由架构决定，不由权重决定** —— 随机初始化的小模型画出的图、建出的 struct，和真权重完全一样。所以：

- 从 HF 拿 `transformer/config.json`
- 按它的比例缩小（宽度 1/16、层数留 2 层）在本地建一个
- 33B 的模型用 1M 的替身就能把 plugin 写完并验证

只有真正要跑标定/导出时才需要真权重。

## 2. 读懂结构

```bash
python -c "
import torch; from diffusers.models import XxxTransformer3DModel as M
m = M(<缩小的参数>)
for n, mod in m.named_modules():
    if isinstance(mod, torch.nn.Linear): print(n, tuple(mod.weight.shape))
"
```

重点回答四个问题：

1. **模型级**：输入投影 / 时间嵌入 / 文本嵌入 / block 列表 / 输出 norm / 输出投影分别叫什么
2. **block 级**：attention 前后的 norm、FFN、以及**有没有 norm 之外的调制**（`mod`）
3. **attention**：q/k/v 是分开的还是融合的？有没有 context 流（`add_*`）？头数存在哪个属性上？
4. **FFN**：SwiGLU 的 gate 和 up 是两个 Linear 还是一个双宽 Linear？

## 3. 写 plugin

`deepcompressor/app/diffusion/models/<model>.py`，最小四件套：

```python
class XxxPlugin(DiffusionModelPlugin):
    names = ("xxx-*",)          # 匹配 pipeline.name
    family = "xxx"              # 输出目录名

    def model_types(self): ...      # 用于类型派发，import 放在方法内部
    def block_types(self): ...
    def dit_model_layout(self, module): ...
    def transformer_block_layout(self, module): ...
```

外部仓库的 import **必须放在方法内部**，注册表本身不能依赖模型权重。写完在 `models/base.py` 的内置模块列表里加上。

参考模板按相似度选：

| 模型形态 | 参考 |
| --- | --- |
| 单流、模型级调制 | `minimax_h3.py` |
| 双流（img/txt 各一套投影） | `flux2_klein.py`、`boogu.py` |
| 投影藏在 processor 上 | `boogu.py` |
| 投影藏在 wrapper 里（`.vid`/`.txt`/`.all`） | `seedvr2.py` |
| 标准 diffusers 命名 | `qwenimage.py`（最短） |

## 4. 验证：覆盖率是唯一可靠的检查

**这一步不能省。** 三个模型接入过程中的问题全是靠它发现的，`named_key_modules()` 不会因为漏了模块而报错 —— 它只是安静地少给你一个。

```python
import torch
from deepcompressor.app.diffusion.models import import_plugin
import_plugin("deepcompressor.app.diffusion.models.<model>")
from deepcompressor.app.diffusion.nn.struct import DiffusionModelStruct

model = build_tiny()
struct = DiffusionModelStruct.construct(model)

keyed = {name for _k, name, *_ in struct.named_key_modules()}
linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
print("未覆盖:", sorted(linears - keyed))       # 必须是空
```

**任何在前向路径上的 Linear 都应该有 key。** 漏掉的不是"被跳过"，是"不存在"—— 量化看不见它，viewer 里它是唯一一个灰边的紫盒子。

接着确认角色和分组对：

```python
from deepcompressor.app.diffusion.nn.grouping import iter_projection_groups, unite_shared_inputs
for g in iter_projection_groups(struct):
    print(g.name, "->", list(g.module_names))
```

- q/k/v 应该在**一个**权重组里
- SwiGLU 的 gate 和 up 应该在**一个**组里，且共享输入组
- attention config 的 `num_query_heads` / `head_size` / `with_rope` / `with_qk_norm` 都要对

## 5. 已知的坑

按踩到的频率排：

### `with_rope` 不声明就是 `False`，而且没人检查

`AttentionStructLayout.with_rope` 默认 `False`，这个标志会流到 `calib/smooth.py` 影响激活侧 smoothing。**qwenimage 漏了很久没人发现**，因为没有任何测试读它。

模型用 RoPE 就必须写：

```python
def attention_layout(self, module, *, parent=None):
    layout = super().attention_layout(module, parent=parent)
    return dataclasses.replace(layout, with_rope=True) if layout else None
```

新加的 rotary 模型记得在 `tests/test_plugin_rope.py` 的 `ROTARY_MODELS` 里加一条。

### 注意力几何：模型不叫 `heads` 就自己声明

`from_layout` 默认读 `module.heads`（diffusers 约定）。SeedVR2 的 `NaSwinAttention` 只有 `head_dim`。用 layout 字段说：

```python
head_size=module.head_dim,
num_query_heads=<自己算>,
with_qk_norm=<自己判断>,
```

### 权重里就融好的 QKV

模型自带一个 3 倍宽的 `proj_qkv`（不是 `fuse_qkv` 变换造出来的），只给 `fused_qkv_proj` 不给 `q/k/v`，核心会自动把三者指向同一个 Linear 并按融合宽度校验。**不要**为了让校验通过去谎报头数。

### 多组输入/输出投影

`DiTModelStructLayout` 只有一个 input_embed 槽和一个 output_embed 槽。多模态模型（H3 有视频+音频两套）用 `extras`：

```python
extras=(
    ExtraModuleLayout(module.audio_proj_in, "audio_proj_in", "input_embed"),
    ExtraModuleLayout(module.audio_proj_out, "audio_proj_out", "output_embed", post=True),
)
```

**复用已有的角色 key**，不要发明新的 —— 这样它自动继承角色表给那类模块的 tier。

### wrapper 要穿透

`MMModule{.vid,.txt}` 这种包装层不是 Linear。在 layout 里直接指到里面的 Linear（rname 写 `proj_qkv.vid`），就能复用标准的双流 struct，不用写自定义 struct 类。

### 同一个 block 类可能有多种形态

SeedVR2 的 `mm_layers=10` 意味着前 10 层是 `.vid`/`.txt` 双流、后 22 层是 `.all` 单流，**类名完全相同**。`transformer_block_layout` 要**看内容判断**而不是看类型：

```python
streams = ("vid", "txt") if hasattr(w, "vid") else ("all",)
```

### 最大的权重可能不是 attention 或 FFN

H3 的 `adaln_proj.linear` 占 33B 里的 13B。它靠 `transformer_mod` 角色接进来 —— block layout 里的 `mod=` 字段。漏了就漏掉了模型的大头。

## 6. 量化配方不在 plugin 里

tier 来自两处，plugin 都不碰：

1. `quant/layers.py` 的内置角色表（`role:embed → bf16`、`role:attn → w4a4` …）
2. 模型 yaml 的 `quant.layers` 有序覆盖规则

大多数模型不用写第 2 条 —— 旧配置里手写的 skip 列表基本都被角色表吸收了。写 yaml 主要是为了 pipeline path、eval protocol、标定数据路径。

plugin 里和配方相邻的是：`export_spec`（导出）、`automatic_graph_transforms`（要不要自动发现 fuse/split 变换）、`build_calib_dataset` 那套。

## 7. 看图确认

```bash
python tools/diffusion/model_outline.py examples/diffusion/configs/model/<model>.yaml \
  --device cuda --json tools/graph_viewer/data/<model>.json
```

没有 pipeline builder 的模型参考 `tools/diffusion/seedvr2_outline.py`：自己建模型 + probe + 复用 `build_payload`，struct 建不起来时自动退化成只画拓扑。

浏览器打开 `outline.html?model=<model>`：

- 紫底 = Linear/Conv（唯一能挂尺度的）
- 边框颜色 = tier，**灰边紫盒子 = 没有 tier，八成是漏了**
- 嵌套框 = 权重组（内）/ 输入组（外）

## 8. 提交前

```bash
python -m pytest tests/ -q          # 必须全过，别只跑自己那个
python -m ruff format <改动的文件>
python -m ruff check <改动的文件>
```

改了核心（`nn/struct/attn.py`、`app/diffusion/nn/struct.py`、`models/base.py`）尤其要跑全量 —— 这些是所有模型共用的。

清单：

- [ ] 覆盖率 100%（前向路径上的 Linear 全有 key）
- [ ] q/k/v 一组，SwiGLU gate+up 一组
- [ ] `with_rope` / `with_qk_norm` / 头数都对
- [ ] 最大的那几个权重都有 key（尤其调制）
- [ ] 外部 import 全在方法内部
- [ ] 全量测试通过
