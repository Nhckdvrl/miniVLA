import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.common.vla_utils import resize_with_pad
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    VLAFlowMatching,
    make_att_2d_masks,
    pad_vector,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from lerobot.utils.import_utils import require_package

from .configuration_smolvla_wm import SmolVLAWMConfig

WM_MAIN_CAMERA = "observation.images.image"  # WM 目标只用主相机（agentview）


class VLAFlowMatchingWM(VLAFlowMatching):
    """VLAFlowMatching + 世界模型辅助头。

    原实现的训练 forward 丢弃 VLM 前缀输出（`(_, suffix_out)`）；这里将其池化后与
    真值动作块的摘要拼接，经 MLP 预测：
      1) 未来主相机帧的 SigLIP 潜变量（冻结视觉塔编码，余弦损失）
      2) 未来本体状态（MSE）
    """

    def __init__(self, config: SmolVLAWMConfig, rtc_processor=None):
        super().__init__(config, rtc_processor=rtc_processor)
        vlm_hidden = self.vlm_with_expert.config.text_config.hidden_size
        act_hidden = 256
        self.wm_action_proj = nn.Linear(self.config.max_action_dim, act_hidden)

        if config.wm_target == "residual_region":
            # v2: 目标是视觉塔 patch token 的 KxK 区域残差, 维度取视觉塔 hidden
            self._tgt_dim = self.vlm_with_expert.config.vision_config.hidden_size
            self._n_region = config.wm_region_grid ** 2
        else:
            self._tgt_dim = vlm_hidden
            self._n_region = 1
        img_out = self._tgt_dim * self._n_region

        # 头的输入维度取决于特征来源: prefix(冻结 VLM 池化 + 动作摘要) 或 expert 中间层隐状态
        self._from_expert = config.wm_feat_source == "expert_layer"
        expert_hidden = self.vlm_with_expert.expert_hidden_size
        in_dim = expert_hidden if self._from_expert else vlm_hidden + act_hidden

        # v3: 每 (视界, 区域) 一个 learned query, 对动作 token 隐状态做 cross-attention 后各自读出
        self._n_horizon = len(config.wm_horizons)
        self._n_slot = self._n_horizon * self._n_region
        self._query_readout = self._from_expert and config.wm_readout == "query"
        if self._query_readout:
            self.wm_queries = nn.Parameter(torch.randn(self._n_slot, expert_hidden) * 0.02)
            self.wm_attn = nn.MultiheadAttention(
                expert_hidden, config.wm_readout_heads, batch_first=True
            )
            self.wm_q_norm = nn.LayerNorm(expert_hidden)
            # 每个 query 只输出自己那个区域的残差
            self.wm_head = nn.Sequential(
                nn.Linear(expert_hidden, config.wm_hidden),
                nn.SiLU(),
                nn.Linear(config.wm_hidden, self._tgt_dim),
            )
            # 未来状态仍由池化特征预测（它本来就是全局量），每个视界一份
            self.wm_state_head = nn.Sequential(
                nn.Linear(expert_hidden, config.wm_hidden // 2),
                nn.SiLU(),
                nn.Linear(config.wm_hidden // 2, self._n_horizon * self.config.max_state_dim),
            )
        else:
            self.wm_head = nn.Sequential(
                nn.Linear(in_dim, config.wm_hidden),
                nn.SiLU(),
                nn.Linear(config.wm_hidden, img_out + self.config.max_state_dim),
            )
        self._vlm_hidden = vlm_hidden

        # v2: 在动作专家第 L 层挂 hook 取隐状态。该层的 mlp 是以模块方式调用的
        # (smolvlm_with_expert.forward 里 `out_emb = layer.mlp(out_emb)`), 故 hook 可触发;
        # 其余部分(q_proj/o_proj 等)被手动展开, 挂在 layer 本身不会触发。
        self._wm_feat = None
        self._wm_capture = False
        if self._from_expert:
            layers = self.vlm_with_expert.lm_expert.layers
            idx = min(config.wm_align_layer, len(layers) - 1)

            def _hook(_module, _inputs, output):
                if self._wm_capture:
                    # 必须 clone: 调用方随后对该张量做 in-place 残差加法
                    self._wm_feat = output.clone()

            layers[idx].mlp.register_forward_hook(_hook)
            self._wm_layer_idx = idx

    def _patch_tokens(self, img: Tensor) -> Tensor:
        """冻结视觉塔取 patch token → (B, P, D_vis)。输入 (B,C,H,W)，值域 [0,1]。

        性能：这条路径在训练主循环之外（`no_grad`），若不显式开 autocast 会退回 fp32 —— 实测
        每步 2.60 s（基线 0.73 s）。开 bf16 后与主干精度一致，且目标只做 4x4 区域池化，
        bf16 的精度损失可忽略。
        """
        vis = self.vlm_with_expert.get_vlm_model().vision_model
        prm = next(vis.parameters())
        size = vis.config.image_size
        img = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
        img = (img * 2.0 - 1.0).to(device=prm.device, dtype=prm.dtype)
        with torch.no_grad(), torch.autocast(device_type=img.device.type, dtype=torch.bfloat16):
            return vis(pixel_values=img).last_hidden_state.float()

    def _to_regions(self, tokens: Tensor) -> Tensor:
        """(B, P, D) 的 patch token 网格 → (B, K*K, D) 区域 token（平均池化）。"""
        b, n, d = tokens.shape
        s = int(n ** 0.5)
        k = self.config.wm_region_grid
        x = tokens.transpose(1, 2).reshape(b, d, s, s)
        x = F.adaptive_avg_pool2d(x, k)
        return x.flatten(2).transpose(1, 2)

    def encode_region_residual(self, cur_img: Tensor, future_img: Tensor) -> Tensor:
        """目标：各视界上 (未来 − 当前) 的 KxK 区域残差 → (B, T, K*K, D_vis)。

        残差形式把"复制当前帧"这条捷径堵死：实测平凡基线 cos 从 0.981 降到 0.141。
        `future_img` 形状 (B, T, C, H, W)，T 为视界数（v3 多尺度时 T>1）。
        """
        b, t = future_img.shape[:2]
        # 全部未来帧 + 当前帧拼成一个 batch 走一次视觉塔
        flat = torch.cat([future_img.flatten(0, 1), cur_img], dim=0)
        regions = self._to_regions(self._patch_tokens(flat))  # (B*T + B, K*K, D)
        fut_r = regions[: b * t].view(b, t, self._n_region, self._tgt_dim)
        cur_r = regions[b * t :].unsqueeze(1)                 # (B, 1, K*K, D)
        return fut_r - cur_r

    def encode_future_image(self, future_img: Tensor) -> Tensor:
        """v1: 冻结视觉塔编码未来帧 → (B, vlm_hidden)。输入 (B,C,H,W)，值域 [0,1]。"""
        if self.config.resize_imgs_with_padding is not None:
            future_img = resize_with_pad(
                future_img,
                self.config.resize_imgs_with_padding[1],
                self.config.resize_imgs_with_padding[0],
                pad_value=0,
            )
        future_img = future_img * 2.0 - 1.0  # SigLIP 值域
        with torch.no_grad():
            emb = self.vlm_with_expert.embed_image(future_img)
        return emb.mean(dim=1).float()

    def forward_with_wm(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        future_img: Tensor | None = None,
        cur_img: Tensor | None = None,
        future_state: Tensor | None = None,
        wm_valid: Tensor | None = None,
        noise=None,
        time=None,
    ) -> tuple[Tensor, Tensor | None, dict]:
        """复刻 VLAFlowMatching.forward 的流匹配损失，并额外返回 WM 辅助损失。"""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        self._wm_capture = self._from_expert and future_img is not None
        self._wm_feat = None
        (prefix_out, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )
        self._wm_capture = False
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")

        wm_loss = None
        wm_metrics: dict = {}
        if future_img is not None:
            # 批内子采样: 辅助损失是正则项, 只对一部分样本计算即可, 省掉大部分视觉塔前向
            sel = None
            if self.config.wm_subsample < 1.0:
                m = max(1, int(round(future_img.shape[0] * self.config.wm_subsample)))
                sel = torch.randperm(future_img.shape[0], device=future_img.device)[:m]

            def _sub(x):
                return x if (sel is None or x is None) else x.index_select(0, sel)

            future_img, cur_img = _sub(future_img), _sub(cur_img)
            future_state, wm_valid = _sub(future_state), _sub(wm_valid)

            v2 = self.config.wm_target == "residual_region"
            if v2:
                target_latent = self.encode_region_residual(cur_img, future_img)  # (B,K*K,D)
            else:
                # v1 legacy 路径只用第一个视界（保持与已跑过的负面对照一致）
                target_latent = self.encode_future_image(future_img[:, 0])  # (B, H_vlm)

            if self._from_expert:
                # v2: 动作专家第 L 层的动作 token 隐状态 —— 梯度回流至专家前 L 层。
                # 该表征已通过注意力融合了(冻结的)VLM 前缀与含噪动作块, 信息量不弱于 v1 的输入,
                # 关键区别是它位于**正在被训练**的计算路径上。
                tokens = self._wm_feat[:, -self.config.chunk_size :].float()  # (B, chunk, H_exp)
                self._wm_feat = None
                if self._query_readout:
                    tok = _sub(tokens)
                    q = self.wm_queries.unsqueeze(0).expand(tok.shape[0], -1, -1)
                    attn_out, _ = self.wm_attn(q, tok, tok, need_weights=False)
                    q_out = self.wm_q_norm(attn_out + q)                      # (B, T*K*K, H_exp)
                    pred_img = self.wm_head(q_out).view(
                        -1, self._n_horizon, self._n_region, self._tgt_dim
                    )                                                        # (B, T, K*K, D_vis)
                    pred_state = self.wm_state_head(tok.mean(dim=1)).view(
                        -1, self._n_horizon, self.config.max_state_dim
                    )                                                        # (B, T, S)
                    pred = None
                else:
                    pred = self.wm_head(_sub(tokens.mean(dim=1)))
            else:
                mask = prefix_pad_masks.unsqueeze(-1).to(prefix_out.dtype)
                pooled = _sub((prefix_out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))
                action_summary = self.wm_action_proj(_sub(actions).float()).mean(dim=1)
                pred = self.wm_head(torch.cat([pooled.float(), action_summary], dim=-1))
            if pred is not None:
                # pool 读出: 一个向量一次性吐出全部 (视界 × 区域) 的残差 + 各视界未来状态
                n_img = self._tgt_dim * self._n_region * self._n_horizon
                pred_img = pred[:, :n_img]
                pred_state = pred[:, n_img:]
                if v2:
                    pred_img = pred_img.view(-1, self._n_horizon, self._n_region, self._tgt_dim)
                    pred_state = pred_state.view(-1, self._n_horizon, self.config.max_state_dim)

            if v2:
                # (B, T, K*K) 逐 (视界, 区域) 余弦 → 区域维取平均 → (B, T)
                loss_img_t = (1.0 - F.cosine_similarity(pred_img, target_latent, dim=-1)).mean(dim=-1)
            else:
                loss_img_t = (1.0 - F.cosine_similarity(pred_img, target_latent, dim=-1)).view(-1, 1)
            if future_state is not None:
                tgt_state = future_state
                if pred_state.ndim == 2:
                    # v1 legacy: 头只输出一个视界的状态 → 目标取第一个视界并保持 (B,1,S),
                    # 否则 (B,S) 与 (B,T,S) 会广播成 (B,B,S)（错误地在 batch 维做外积）
                    tgt_state = future_state[:, :1]
                    pred_state = pred_state.unsqueeze(1)
                loss_state_t = F.mse_loss(pred_state, tgt_state, reduction="none").mean(dim=-1)
            else:
                loss_state_t = torch.zeros_like(loss_img_t)

            per_t = loss_img_t + self.config.wm_state_weight * loss_state_t  # (B, T)
            if wm_valid is not None:
                # 每个视界各自判定有效性: 越过 episode 末尾的视界不计损失。
                # 先在视界维按有效数归一得到每样本损失, 再对至少有一个有效视界的样本取平均。
                v = wm_valid.view(per_t.shape)
                n_valid = v.sum(dim=1)
                per_sample = (per_t * v).sum(dim=1) / n_valid.clamp_min(1e-6)
                has_valid = (n_valid > 0).float()
                wm_loss = (per_sample * has_valid).sum() / has_valid.sum().clamp_min(1)
                wm_metrics["wm_valid_frac"] = v.mean().item()
                loss_img = (loss_img_t * v).sum() / v.sum().clamp_min(1e-6)
                loss_state = (loss_state_t * v).sum() / v.sum().clamp_min(1e-6)
            else:
                wm_loss = per_t.mean()
                loss_img, loss_state = loss_img_t.mean(), loss_state_t.mean()
            wm_metrics["wm_loss_img"] = float(loss_img)
            wm_metrics["wm_loss_state"] = float(loss_state)

        return losses, wm_loss, wm_metrics


class SmolVLAWMPolicy(SmolVLAPolicy):
    """SmolVLA + WM 辅助头策略。推理路径与 SmolVLA 完全相同（WM 头不参与）。"""

    config_class = SmolVLAWMConfig
    name = "smolvla_wm"

    def __init__(self, config: SmolVLAWMConfig, **kwargs):
        require_package("transformers", extra="smolvla")
        # 跳过 SmolVLAPolicy.__init__（避免先构建一遍普通 VLAFlowMatching 再替换），
        # 直接走 PreTrainedPolicy 初始化后构建 WM 版模型。
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = VLAFlowMatchingWM(config, rtc_processor=self.rtc_processor)
        self.reset()

    # ---- 时间维拆分：delta_indices=[0, offset] 导致 obs 带未来帧 ----
    def _split_temporal(self, batch: dict) -> tuple[dict, Tensor | None, Tensor | None, Tensor | None]:
        batch = dict(batch)  # 浅拷贝，避免污染调用方
        future_img = None
        future_state = None
        wm_valid = None

        for key in list(batch.keys()):
            value = batch[key]
            if not torch.is_tensor(value):
                continue
            # 时间维布局: [当前, 未来_1, ..., 未来_T]（T = len(config.wm_horizons)）
            if key.startswith("observation.images.") and value.ndim == 5:
                if key == WM_MAIN_CAMERA:
                    future_img = value[:, 1:]  # (B, T, C, H, W)
                batch[key] = value[:, 0]
            elif key == OBS_STATE and value.ndim == 3:
                future_state = value[:, 1:]  # (B, T, S)
                batch[key] = value[:, 0]

        pad_key = f"{WM_MAIN_CAMERA}_is_pad"
        if pad_key in batch and torch.is_tensor(batch[pad_key]) and batch[pad_key].ndim == 2:
            # 每个视界各自判定是否越过 episode 末尾 → (B, T)
            wm_valid = (~batch[pad_key][:, 1:]).float()

        return batch, future_img, future_state, wm_valid

    def forward(self, batch: dict, noise=None, time=None, reduction: str = "mean"):
        batch, future_img, future_state, wm_valid = self._split_temporal(batch)

        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("action_is_pad")

        if future_state is not None:
            future_state = pad_vector(future_state, self.config.max_state_dim).float()

        loss_dict = {}
        losses, wm_loss, wm_metrics = self.model.forward_with_wm(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            actions,
            future_img=future_img,
            cur_img=batch.get(WM_MAIN_CAMERA),
            future_state=future_state,
            wm_valid=wm_valid,
            noise=noise,
            time=time,
        )
        original_action_dim = self.config.action_feature.shape[0]
        losses = losses[:, :, :original_action_dim]
        loss_dict["losses_after_forward"] = losses.clone().mean().item()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone().mean().item()

        losses = losses[:, :, : self.config.max_action_dim]

        if reduction == "none":
            # RA-BC 等按样本加权路径：WM 损失按样本均摊加入
            if actions_is_pad is None:
                per_sample_loss = losses.mean(dim=(1, 2))
            else:
                num_valid = ((~actions_is_pad).sum(dim=1) * losses.shape[-1]).clamp_min(1)
                per_sample_loss = losses.sum(dim=(1, 2)) / num_valid
            if wm_loss is not None:
                per_sample_loss = per_sample_loss + self.config.wm_weight * wm_loss
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict

        if actions_is_pad is None:
            loss = losses.mean()
        else:
            num_valid = ((~actions_is_pad).sum() * losses.shape[-1]).clamp_min(1)
            loss = losses.sum() / num_valid
        loss_dict["flow_loss"] = loss.item()

        if wm_loss is not None:
            loss = loss + self.config.wm_weight * wm_loss
            loss_dict["wm_loss"] = wm_loss.item()
            loss_dict.update(wm_metrics)

        loss_dict["loss"] = loss.item()
        return loss, loss_dict
