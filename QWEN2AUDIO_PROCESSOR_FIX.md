# Qwen2-Audio Processor Expansion Fix

## 1. 背景

本次修改的目标是让 `ms-swift` 中的 `Qwen2Audio` 编码流程与 Hugging Face `Qwen2AudioProcessor` 的标准用法对齐，特别是对齐下面这条语义：

```python
processor(text=..., audio=..., sampling_rate=...)
```

问题出现在 SpeechRE 任务上。原始 Swift 的 `Qwen2AudioTemplate` 在处理音频时，并不是完全交给 `processor` 去做文本和音频的联合编码，而是：

1. 模板先插入单个 `<|AUDIO|>` 占位符
2. 文本部分自己走 tokenizer
3. 音频部分自己走 feature extractor
4. 再在 Swift 内部手工把单个 `<|AUDIO|>` 扩成多个音频 token

这和 `Qwen2AudioProcessor` 的真实行为并不一致。尤其在较新的 `transformers` 版本里，音频 token 的展开逻辑应该发生在 processor 内部，而不是模型侧或模板侧手工拼接。


## 2. 关键现象

用户最初观察到以下现象：

1. 使用 `transformers==4.48.0` 时还能“勉强跑”，但 SFT 后生成结果错乱
2. 日志会提示：

```text
Expanding inputs for audio tokens in Qwen2Audio should be done in processing.
```

3. 将同样的数据用自定义 datamodule 按如下方式处理时是正常的：

```python
processor(text=prompt_texts, audio=audio_list, sampling_rate=...)
```

而 Swift 原始实现并没有完全采用这条路径。


## 3. 根因分析

### 3.1 `replace_tag()` 不是问题本体

`Qwen2AudioTemplate.replace_tag()` 只负责把 `<audio>` 标签替换成：

```text
<|audio_bos|><|AUDIO|><|audio_eos|>
```

它本来就不应该在这里直接生成：

```text
<|audio_bos|><|AUDIO|> * n <|audio_eos|>
```

真正的 `n` 应该由 `processor(text=..., audio=...)` 根据音频特征长度自动决定。


### 3.2 旧 Swift 逻辑的问题

旧逻辑的问题不在 `replace_tag()`，而在 `Qwen2AudioTemplate._encode()` 之后的编码路径：

1. 文本 token 和音频特征是分开处理的
2. 音频 token 的展开由 Swift 自己完成
3. 这条路径与 Hugging Face 的 `Qwen2AudioProcessor` 内部规则不完全一致

结果就是：

1. 老版本可能“不报错但效果错”
2. 新版本 `transformers` 会暴露更多接口不兼容问题


### 3.3 训练过程中踩到的 3 个接口坑

在把路径改成 processor 驱动后，又连续暴露出 3 个版本兼容问题：

#### 坑 1：`audio` / `audios` 参数名差异

在不同版本或不同 processor 实现里，参数名可能是：

```python
audio=...
```

也可能是：

```python
audios=...
```

如果传错，会出现音频被忽略的情况，例如：

```text
Keyword argument `audios` is not a valid argument for this processor and will be ignored.
```

这时训练虽然能跑，但模型其实几乎只看到了文本，音频没有真正参与编码。

#### 坑 2：`return_attention_mask` 重复传递

在 `transformers==4.48.0` 下，如果 Swift 顶层把 `return_attention_mask=True` 传给 `Qwen2AudioProcessor`，而 processor 内部又继续传给 feature extractor，会触发：

```text
got multiple values for keyword argument 'return_attention_mask'
```

因此这个参数不能再由 Swift 顶层重复传递。

#### 坑 3：`text_kwargs` 在 4.48.0 中不兼容

在 `transformers==4.48.0` 下，`Qwen2AudioProcessor` 并不会安全地消费：

```python
text_kwargs={'add_special_tokens': False}
```

未知参数会继续下传给 tokenizer，最终导致：

```text
PreTrainedTokenizerFast._batch_encode_plus() got an unexpected keyword argument 'text_kwargs'
```

所以不能简单认为“只要 `__call__` 有 `**kwargs` 就支持 `text_kwargs`”。这一点必须显式判断。


## 4. 本次实际修改

### 4.1 `swift/template/templates/qwen.py`

核心改动在：

```text
swift/template/templates/qwen.py
```

主要修改如下：

1. 为 `Qwen2AudioTemplate` 新增 `_encode_context_list_with_processor()`
2. 对包含 `<|AUDIO|>` 的上下文，直接调用 `self.processor(...)`
3. 让 `<|AUDIO|>` 的展开由 processor 完成，而不是 Swift 手工扩展
4. 保留原来的标签监督逻辑，但把音频占位 token 对应的 label 置为 `-100`
5. 增加音频数量一致性检查，避免模板中的 `<|AUDIO|>` 数量与真实音频数量不一致

当前兼容逻辑的关键点是：

1. 优先检查 `processor.__call__` 是否显式声明 `audio`
2. 若没有 `audio`，再检查是否声明 `audios`
3. 只有显式声明了 `text_kwargs`，才传 `text_kwargs`
4. 否则退回到顶层 `add_special_tokens=False`
5. 不再从 Swift 顶层传 `return_attention_mask`

这几条是为了同时兼容：

1. `transformers==4.48.0`
2. 较新版本中可能变化的 processor 参数接口


### 4.2 `swift/model/models/qwen.py`

将 Qwen2-Audio 相关模型的依赖要求更新为：

```text
transformers>=4.48,<5
```

对应文件：

```text
swift/model/models/qwen.py
```


### 4.3 文档和示例同步

以下文件同步更新了 Qwen2-Audio 的依赖说明：

1. `docs/source/Instruction/Supported-models-and-datasets.md`
2. `docs/source_en/Instruction/Supported-models-and-datasets.md`
3. `examples/train/multimodal/audio.sh`


### 4.4 测试补充

新增/更新测试文件：

```text
tests/general/test_qwen2_audio_template.py
```

覆盖了两种情况：

1. processor 使用 `audio=` 参数
2. processor 使用 `audios=` 参数

这样后续改动时，可以更快发现接口兼容性回退。


## 5. 修复后的正确行为

修复后应满足以下行为：

1. 对于包含音频的样本，`Qwen2AudioTemplate` 应通过 `processor(text=..., audio=...)` 完成联合编码
2. `INPUT` 中的音频 token 不应固定为单个 `[151646 * 1]`
3. 音频 token 的展开长度应由 processor 根据音频特征自动决定
4. 不应再出现：

```text
Keyword argument `audios` is not a valid argument for this processor and will be ignored.
```

5. 不应再出现：

```text
got multiple values for keyword argument 'return_attention_mask'
```

6. 不应再出现：

```text
unexpected keyword argument 'text_kwargs'
```


## 6. 验证结果

修复完成后，训练和验证已经能够正常进行，并且出现了如下正向信号：

1. 训练不再卡在 dataset encode 阶段
2. 验证输出不再是固定的 `Audio 1 user` / `None`
3. 不同样本已经出现不同预测，说明音频信息开始真正参与建模
4. CoNLL04 实验中，验证指标已经不再全为 0，例如：

```text
eval_f1     = 0.1687
eval_ner_f1 = 0.4484
eval_re_f1  = 0.6189
```

这说明链路层面的错误已经修复，后续就是正常的模型训练和调参问题。


## 7. 数据格式注意事项

这个问题排查过程中，还确认了一个非常重要的点：

### 7.1 SFT 监督答案看的是 `messages` 最后一轮 assistant

Swift 的模板训练主要监督：

1. `messages` 中最后一个 `assistant` 回合
2. 或者经预处理后映射成的顶层 `response`

它**不会**把你自定义的顶层 `labels` 字段自动当作 SFT 监督答案。

### 7.2 推理结果文件里的 `response` / `labels` 含义不同

在推理/评测导出的 jsonl 里，通常是：

1. `response`：模型预测
2. `labels`：参考答案

因此不要把推理输出文件误当作训练数据直接回喂。


## 8. 后续维护建议

### 8.1 如果以后升级 `transformers`

优先检查：

1. `Qwen2AudioProcessor.__call__` 的参数名是 `audio` 还是 `audios`
2. 是否显式支持 `text_kwargs`
3. 是否内部已经处理 `return_attention_mask`

不要仅仅根据 `**kwargs` 猜测接口支持情况。

### 8.2 如果再次出现“训练能跑但预测全一样”

优先排查下面两件事：

1. processor 是否真的消费了音频，而不是把音频参数忽略了
2. 训练数据中的监督答案是否正确落在 `messages` 的 assistant 回合里


## 9. 本次修复的核心结论

一句话总结：

> `Qwen2Audio` 的音频 token 展开应该发生在 `processor(text=..., audio=...)` 内部，而不是由 Swift 模板侧手工扩展。

本次修复的本质，就是把 Swift 的 `Qwen2AudioTemplate` 从“手工对齐 processor”改成“真正走 processor 语义”，并补齐 `transformers==4.48.0` 与后续接口差异的兼容逻辑。
