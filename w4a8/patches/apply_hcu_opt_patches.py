#!/usr/bin/env python3
"""Reversible, idempotent, env-gated SGLang/MegaMoE optimization patcher for GLM-5.3 INT4 W4A8 on Hygon DCU (gfx938).

Usage inside serving container:
  python3 w4a8/patches/apply_hcu_opt_patches.py --apply
  python3 w4a8/patches/apply_hcu_opt_patches.py --verify
  python3 w4a8/patches/apply_hcu_opt_patches.py --revert
"""
import argparse
import hashlib
import os
import py_compile
import shutil
import sys
import sysconfig
import time

PURELIB = sysconfig.get_paths()["purelib"]
BACKUP_ROOT = os.environ.get(
    "HCU_W4A8_BACKUP_ROOT",
    os.path.join(PURELIB, ".hcu_w4a8_opt_backups"),
)
LOADER_REL = "sglang/srt/hcu_w4a8_ext_loader.py"
LOADER_PATH = os.path.join(PURELIB, LOADER_REL)

TARGET_RELS = [
    "sglang/srt/speculative/draft_lm_head_vp.py",
    "sglang/srt/layers/moe/token_dispatcher/deepep.py",
    "sglang/srt/layers/moe/ep_moe/layer.py",
    "sglang/srt/layers/attention/dsa_backend.py",
    "sglang/srt/layers/attention/dsa/dsa_topk_backend.py",
    "megamoe/w4a8.py",
    "sglang/srt/layers/moe/mega_moe.py",
    "sglang/srt/models/deepseek_common/glm_prefill_kv_fusion.py",
    "sglang/srt/managers/scheduler_components/batch_result_processor.py",
    "sglang/srt/disaggregation/decode.py",
    "sglang/srt/disaggregation/prefill.py",
    "sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py",
]

TARGETS = [os.path.join(PURELIB, r) for r in TARGET_RELS]

LOADER_CODE = '''"""Lazy loader for custom gfx938 HIP kernels (hcu_w4a8_ext.so)."""
import os
import sys

_EXT = None


def get_hcu_w4a8_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    ext_dir = os.environ.get("HCU_W4A8_EXT_DIR", "")
    if ext_dir and os.path.isdir(ext_dir) and ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    import hcu_w4a8_ext as _m
    _EXT = _m
    return _EXT
'''


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_path(path: str) -> str:
    rel = os.path.relpath(path, PURELIB)
    return os.path.join(BACKUP_ROOT, "pristine", rel)


def ensure_backups():
    for p in TARGETS:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Target file not found in container: {p}")
        bp = backup_path(p)
        os.makedirs(os.path.dirname(bp), exist_ok=True)
        if not os.path.exists(bp):
            shutil.copy2(p, bp)
            print(f"[backup] saved pristine {p} -> {bp}")


def restore_from_backups(remove_ext: bool = False):
    ts = time.strftime("%Y%m%d_%H%M%S")
    restored = 0
    for p in TARGETS:
        bp = backup_path(p)
        if os.path.exists(bp):
            rel = os.path.relpath(p, PURELIB)
            snap = os.path.join(BACKUP_ROOT, f"pre_restore_{ts}", rel)
            os.makedirs(os.path.dirname(snap), exist_ok=True)
            if os.path.exists(p):
                shutil.copy2(p, snap)
            shutil.copy2(bp, p)
            py_compile.compile(p, doraise=True)
            assert _sha256(p) == _sha256(bp), f"SHA256 mismatch after restoring {p}!"
            restored += 1
            print(f"[revert] restored byte-identical {rel}")
    if os.path.exists(LOADER_PATH):
        os.remove(LOADER_PATH)
        print(f"[revert] removed {LOADER_REL}")
    ext_so = os.path.join(PURELIB, "hcu_w4a8_ext.so")
    if remove_ext and os.path.exists(ext_so):
        os.remove(ext_so)
        print("[revert] removed hcu_w4a8_ext.so from site-packages")
    print(f"REVERT COMPLETE: {restored} files verified byte-identical to pristine backups.")


def replace_once(content: str, old: str, new: str, label: str) -> str:
    cnt = content.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] expected 1 match, got {cnt}")
    return content.replace(old, new, 1)


def target(rel: str) -> str:
    return os.path.join(PURELIB, rel)


def apply_all(scope: str = "all"):
    assert scope in ("all", "prefill", "decode"), f"Invalid scope: {scope}"
    do_prefill = scope in ("all", "prefill")
    do_decode = scope in ("all", "decode")

    ensure_backups()
    # Always start from pristine backups so --apply (and switching --scope) is 100% idempotent
    for p in TARGETS:
        shutil.copy2(backup_path(p), p)

    with open(LOADER_PATH, "w", encoding="utf-8") as f:
        f.write(LOADER_CODE)
    py_compile.compile(LOADER_PATH, doraise=True)
    print(f"[apply] wrote {LOADER_REL} (scope={scope})")

    if do_decode:
        _apply_decode_vp_and_deepep()
    _apply_dsa_backend(do_prefill=do_prefill, do_decode=do_decode)
    _apply_dsa_topk()
    if do_prefill:
        _apply_prefill_megamoe_and_fusion()
    if do_decode:
        _apply_decode_disagg()
    if do_prefill:
        _apply_prefill_disagg_and_qcat()
    print(f"ALL INT4/W4A8 PATCHES APPLIED SUCCESSFULLY (scope={scope}).")


def _apply_decode_vp_and_deepep():
    # 1. draft_lm_head_vp.py: tune (19360, 6144) skinny config + optional graph-bucket row slicing
    p = target("sglang/srt/speculative/draft_lm_head_vp.py")
    s = open(p, encoding="utf-8").read()
    s = replace_once(
        s,
        "    (19360, 6144): (1, 1, 1),",
        "    (19360, 6144): (2, 2, 1),",
        "draft_vp_skinny_tune",
    )
    old_vp = """        if local_rows:
            self.local_hidden[:local_rows].copy_(hidden_states)
        if local_rows < self.max_rows_per_rank:
            self.local_hidden[local_rows:].zero_()
        if self.hidden_gather is None:
            torch.distributed.all_gather_into_tensor(
                self.gathered_hidden, self.local_hidden, group=self.process_group
            )
        else:
            self.hidden_gather.all_gather_unreg(
                self.local_hidden, out=self.gathered_hidden
            )

        if _try_skinny_mm_(self.gathered_hidden, self.weight_shard_t, self.local_logits) is None:
            torch.mm(
                self.gathered_hidden,
                self.weight_shard_t,
                out=self.local_logits,
            )
        if logit_scale is not None:
            self.local_logits.mul_(logit_scale)
        if final_logit_softcapping:
            self.local_logits.div_(final_logit_softcapping)
            self.local_logits.tanh_()
            self.local_logits.mul_(final_logit_softcapping)

        local_scores, local_token_ids = torch.max(self.local_logits, dim=-1)
        self.local_candidates[:, 0].copy_(local_scores)
        # Vocabulary shards are much smaller than FP32's exact integer range.
        self.local_candidates[:, 1].copy_(local_token_ids)
        torch.distributed.all_gather_into_tensor(
            self.gathered_candidates,
            self.local_candidates,
            group=self.process_group,
        )

        gathered_candidates = self.gathered_candidates.view(
            self.vp_size,
            self.total_rows,
            2,
        )
        global_scores, global_token_ids = select_global_top1_from_candidates(
            gathered_candidates,
            self.shard_size,
        )
        local_start = self.vp_rank * self.max_rows_per_rank
        local_end = local_start + local_rows
        return (
            global_scores[local_start:local_end],
            global_token_ids[local_start:local_end],
        )"""
    new_vp = """        slice_graph_rows = (
            os.environ.get("SGLANG_HCU_DRAFT_VP_SLICE_ROWS", "0") == "1"
            and torch.cuda.is_current_stream_capturing()
            and local_rows > 0
        )
        active_per_rank = (
            min(self.max_rows_per_rank, ((local_rows + 7) // 8) * 8)
            if slice_graph_rows
            else self.max_rows_per_rank
        )
        active_total = self.vp_size * active_per_rank
        lh = self.local_hidden[:active_per_rank]
        gh = self.gathered_hidden[:active_total]
        ll = self.local_logits[:active_total]
        lc = self.local_candidates[:active_total]
        gc = self.gathered_candidates[: self.vp_size * active_total]

        if local_rows:
            lh[:local_rows].copy_(hidden_states)
        if local_rows < active_per_rank:
            lh[local_rows:].zero_()
        if self.hidden_gather is None:
            torch.distributed.all_gather_into_tensor(
                gh, lh, group=self.process_group
            )
        else:
            self.hidden_gather.all_gather_unreg(lh, out=gh)

        if _try_skinny_mm_(gh, self.weight_shard_t, ll) is None:
            torch.mm(gh, self.weight_shard_t, out=ll)
        if logit_scale is not None:
            ll.mul_(logit_scale)
        if final_logit_softcapping:
            ll.div_(final_logit_softcapping)
            ll.tanh_()
            ll.mul_(final_logit_softcapping)

        local_scores, local_token_ids = torch.max(ll, dim=-1)
        lc[:, 0].copy_(local_scores)
        lc[:, 1].copy_(local_token_ids)
        torch.distributed.all_gather_into_tensor(
            gc,
            lc,
            group=self.process_group,
        )

        gathered_candidates = gc.view(
            self.vp_size,
            active_total,
            2,
        )
        global_scores, global_token_ids = select_global_top1_from_candidates(
            gathered_candidates,
            self.shard_size,
        )
        local_start = self.vp_rank * active_per_rank
        local_end = local_start + local_rows
        return (
            global_scores[local_start:local_end],
            global_token_ids[local_start:local_end],
        )"""
    s = replace_once(s, old_vp, new_vp, "draft_vp_slice_rows")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")

    # 2. deepep.py + ep_moe/layer.py: contiguity-checked zero_copy combine hook
    p = target("sglang/srt/layers/moe/token_dispatcher/deepep.py")
    s = open(p, encoding="utf-8").read()
    old_dc = """            if use_groupgemm:
                combined_hidden_states, event, hook = buffer.low_latency_combine(
                    x=hidden_states,
                    topk_idx=topk_ids,
                    topk_weights=topk_weights,
                    handle=self.handle,
                    zero_copy=False,
                    async_finish=not self.return_recv_hook,
                    return_recv_hook=self.return_recv_hook,
                    **overlap_args_dict,
                )"""
    new_dc = """            if use_groupgemm:
                _zc = (
                    os.environ.get("SGLANG_DEEPEP_ZERO_COPY_COMBINE", "0") == "1"
                    and hidden_states.data_ptr()
                    == buffer.get_next_low_latency_combine_buffer(self.handle).data_ptr()
                )
                combined_hidden_states, event, hook = buffer.low_latency_combine(
                    x=hidden_states,
                    topk_idx=topk_ids,
                    topk_weights=topk_weights,
                    handle=self.handle,
                    zero_copy=_zc,
                    async_finish=not self.return_recv_hook,
                    return_recv_hook=self.return_recv_hook,
                    **overlap_args_dict,
                )"""
    s = replace_once(s, old_dc, new_dc, "deepep_zero_copy")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")

    p = target("sglang/srt/layers/moe/ep_moe/layer.py")
    s = open(p, encoding="utf-8").read()
    old_ep = """        # ---- second GEMM ----
        n2 = w2_scales.size(1)
        down_output = torch.empty(
            (num_groups, m, n2), device=q_a2_all.device, dtype=torch.bfloat16
        )

        grouped_w4a8_op(
            q_a2_all,
            q_a2_scale,
            w2_weight,
            w2_scales,
            down_output,
            masked_m,
            expected_m,
        )"""
    new_ep = """        # ---- second GEMM ----
        n2 = w2_scales.size(1)
        down_output = None
        if os.environ.get("SGLANG_DEEPEP_ZERO_COPY_COMBINE", "0") == "1":
            _ll = getattr(self.dispatcher, "_low_latency_dispatcher", None)
            if _ll is not None and getattr(_ll, "handle", None) is not None:
                _cand = _ll._get_buffer().get_next_low_latency_combine_buffer(_ll.handle)
                if (
                    _cand.shape == (num_groups, m, n2)
                    and _cand.dtype == torch.bfloat16
                    and _cand.is_contiguous()
                ):
                    down_output = _cand
        if down_output is None:
            down_output = torch.empty(
                (num_groups, m, n2), device=q_a2_all.device, dtype=torch.bfloat16
            )

        grouped_w4a8_op(
            q_a2_all,
            q_a2_scale,
            w2_weight,
            w2_scales,
            down_output,
            masked_m,
            expected_m,
        )"""
    s = replace_once(s, old_ep, new_ep, "ep_moe_zero_copy")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")


def _apply_dsa_backend(do_prefill: bool, do_decode: bool):
    # 3. dsa_backend.py: 4-layer amortized Dedup+MLS decode + LayerSplit physical KV compact + zero-copy q_all + fast_cat_kv_bf16 + paged_dequant_fast
    p = target("sglang/srt/layers/attention/dsa_backend.py")
    s = open(p, encoding="utf-8").read()
    old_trans = """    def _translate_main_kv_loc_to_compact(self, loc: torch.Tensor) -> torch.Tensor:
        translate = getattr(
            self.token_to_kv_pool, "translate_main_kv_loc_to_compact", None
        )
        return loc if translate is None else translate(loc)"""
    new_trans = """    def _translate_main_kv_loc_to_compact(self, loc: torch.Tensor) -> torch.Tensor:
        translate = getattr(
            self.token_to_kv_pool, "translate_main_kv_loc_to_compact", None
        )
        if translate is None:
            return loc
        metadata = getattr(self, "forward_metadata", None)
        if (
            metadata is not None
            and loc is metadata.page_table_1_flattened
            and os.environ.get("SGLANG_HCU_COMPACT_KV_LAYER_SPLIT", "1") == "1"
        ):
            plan_obj = getattr(self.token_to_kv_pool, "_active_main_kv_page_plan", None)
            cached = getattr(self, "_hcu_translated_pt1_entry", None)
            if cached is not None and cached[0] is metadata and cached[1] is plan_obj:
                return cached[2]
            out = translate(loc)
            self._hcu_translated_pt1_entry = (metadata, plan_obj, out)
            return out
        return translate(loc)"""
    if do_prefill:
        s = replace_once(s, old_trans, new_trans, "dsa_cache_translated_pt1")

    old_cmp_gate = """        if not (
            (
                envs.SGLANG_GLM_OPT_PREFILL.get()
                or envs.SGLANG_GLM_PREFILL_PHYSICAL_KV_COMPACT.get()
            )
            and self._glm_prefill_ep_gather_k8_eligible
        ):
            return None"""
    new_cmp_gate = """        _ls_compact_ok = (
            os.environ.get("SGLANG_HCU_COMPACT_KV_LAYER_SPLIT", "1") == "1"
            and self._prefill_kv_compact_model
            and effective_forward_mode(forward_batch) == ForwardMode.EXTEND
            and forward_batch.attn_cp_metadata is not None
            and forward_batch.extend_prefix_lens_cpu is not None
            and any(forward_batch.extend_prefix_lens_cpu)
            and self.dsa_prefill_impl == "flashmla_sparse"
        )
        if not (
            (
                envs.SGLANG_GLM_OPT_PREFILL.get()
                or envs.SGLANG_GLM_PREFILL_PHYSICAL_KV_COMPACT.get()
            )
            and (self._glm_prefill_ep_gather_k8_eligible or _ls_compact_ok)
        ):
            return None"""
    if do_prefill:
        s = replace_once(s, old_cmp_gate, new_cmp_gate, "dsa_compact_ls_gate")
        s = replace_once(
            s,
            "            and flattenmap is metadata.page_table_1_flattened",
            '            and (flattenmap is metadata.page_table_1_flattened or (getattr(self, "_hcu_translated_pt1_entry", None) is not None and self._hcu_translated_pt1_entry[0] is metadata and flattenmap is self._hcu_translated_pt1_entry[2]))',
            "dsa_compact_ls_flattenmap",
        )

    old_cmp_body = """        compact_kv = dequantize_k_cache_paged(raw, plan.physical_rows)
        compact_indices = remap_physical_kv_indices(indices, plan)
        return compact_kv, compact_indices"""
    new_cmp_body = """        if os.environ.get("SGLANG_HCU_FAST_KV_OPS", "0") == "1" and raw.shape[-1] == 656 and plan.physical_rows.dtype == torch.int32:
            from sglang.srt.hcu_w4a8_ext_loader import get_hcu_w4a8_ext
            compact_kv = get_hcu_w4a8_ext().paged_dequant_fast(raw, plan.physical_rows)
        else:
            compact_kv = dequantize_k_cache_paged(raw, plan.physical_rows)
        _idx_key = (id(metadata), id(plan), indices.data_ptr(), indices._version)
        _idx_cache = getattr(self, "_hcu_compact_idx_cache", None)
        if getattr(layer, "reuse_topk_indices", False) and _idx_cache is not None and _idx_cache[0] == _idx_key:
            compact_indices = _idx_cache[1]
        else:
            compact_indices = remap_physical_kv_indices(indices, plan)
            self._hcu_compact_idx_cache = (_idx_key, compact_indices)
        return compact_kv, compact_indices"""
    if do_prefill:
        s = replace_once(s, old_cmp_body, new_cmp_body, "dsa_compact_dequant")

    old_pref_kv = """                    if compact is None:
                        kv_cache = dequantize_k_cache_paged(
                            kv_cache, page_table_1_flattened
                        )
                    else:
                        kv_cache, page_table_1 = compact
                        preserve_indices_order = True
                else:
                    kv_cache = _cat([k, k_rope], dim=-1)

            if q_rope is not None:
                q_all = concat_mla_absorb_q_general(q_nope, q_rope)"""
    new_pref_kv = """                    if compact is None:
                        if os.environ.get("SGLANG_HCU_FAST_KV_OPS", "0") == "1" and kv_cache.shape[-1] == 656 and page_table_1_flattened.dtype == torch.int32:
                            from sglang.srt.hcu_w4a8_ext_loader import get_hcu_w4a8_ext
                            kv_cache = get_hcu_w4a8_ext().paged_dequant_fast(kv_cache, page_table_1_flattened)
                        else:
                            kv_cache = dequantize_k_cache_paged(
                                kv_cache, page_table_1_flattened
                            )
                    else:
                        kv_cache, page_table_1 = compact
                        preserve_indices_order = True
                else:
                    if (
                        os.environ.get("SGLANG_HCU_FAST_KV_OPS", "0") == "1"
                        and k.dtype == torch.bfloat16
                        and k_rope.dtype == torch.bfloat16
                        and k.shape[-1] == 512
                        and k_rope.shape[-1] == 64
                        and k.stride(-1) == 1
                        and k_rope.stride(-1) == 1
                    ):
                        from sglang.srt.hcu_w4a8_ext_loader import get_hcu_w4a8_ext
                        kv_cache = get_hcu_w4a8_ext().fast_cat_kv_bf16(k, k_rope)
                    else:
                        kv_cache = _cat([k, k_rope], dim=-1)

            if q_rope is not None:
                if (
                    q_nope.ndim == 3
                    and q_rope.ndim == 3
                    and q_nope.shape[:-1] == q_rope.shape[:-1]
                    and (q_nope.shape[-1], q_rope.shape[-1]) == (512, 64)
                    and q_nope.dtype == q_rope.dtype == torch.bfloat16
                    and q_nope.stride() == q_rope.stride() == (q_nope.shape[1] * 576, 576, 1)
                    and q_rope.data_ptr() == q_nope.data_ptr() + 1024
                ):
                    q_all = q_nope.as_strided((q_nope.shape[0], q_nope.shape[1], 576), (q_nope.shape[1] * 576, 576, 1))
                else:
                    q_all = concat_mla_absorb_q_general(q_nope, q_rope)"""
    if do_prefill:
        s = replace_once(s, old_pref_kv, new_pref_kv, "dsa_prefill_fast_kv")

    old_mla_dec = """        else:
            o, lse = flash_mla_with_kvcache(
                q=q_input,
                k_cache=kv_cache,
                cache_seqlens=cache_seqlens,
                head_dim_v=v_head_dim,
                tile_scheduler_metadata=flashmla_metadata.flashmla_metadata,
                num_splits=flashmla_metadata.num_splits,
                softmax_scale=sm_scale,
                indices=indices,
                # doc says it is not used, but if pass in None then error
                block_table=torch.empty(
                    (q_input.shape[0], 0), dtype=torch.int32, device=q_input.device
                ),
                is_fp8_kvcache=True,
            )"""
    new_mla_dec = """        elif (
            _is_hcu
            and self._prefill_kv_compact_model
            and os.environ.get("SGLANG_HCU_DEDUP_MLA_DECODE", "0") == "1"
            and is_decode_family
            and not return_lse
            and q_input.dtype == torch.bfloat16
            and q_input.shape[1] == 1
            and q_input.shape[-1] == 576
            and v_head_dim == 512
            and self.kv_cache_dim == 656
            and self.dsa_index_topk == 2048
            and kv_cache.is_contiguous()
            and indices.dtype == torch.int32
            and indices.is_contiguous()
            and q_input.shape[0] <= int(os.environ.get("SGLANG_HCU_DEDUP_MLA_MAX_M", "192"))
            and (
                not torch.cuda.is_current_stream_capturing()
                or q_input.shape[0] >= int(os.environ.get("SGLANG_HCU_DEDUP_MLA_MIN_M", "48"))
            )
        ):
            from sglang.srt.hcu_w4a8_ext_loader import get_hcu_w4a8_ext
            ext = get_hcu_w4a8_ext()
            m_q = q_input.shape[0]
            max_m_cfg = int(os.environ.get("SGLANG_HCU_DEDUP_MLA_MAX_M", "192"))
            total_slots = kv_cache.shape[0] * self.real_page_size
            max_cap = min(total_slots, max_m_cfg * 2048)
            ws_key = (total_slots, max_m_cfg, q_input.device)
            if getattr(self, "_dedup_ws_key", None) != ws_key:
                if torch.cuda.is_current_stream_capturing():
                    _alloc_s = getattr(self, "_dedup_alloc_stream", None)
                    if _alloc_s is None:
                        _alloc_s = torch.cuda.Stream(device=q_input.device)
                        self._dedup_alloc_stream = _alloc_s
                    with torch.cuda.stream(_alloc_s):
                        self._dedup_bitmap = torch.zeros(
                            ((total_slots + 31) // 32,), dtype=torch.int32, device=q_input.device
                        )
                        self._dedup_p2c = torch.zeros(
                            (total_slots,), dtype=torch.int32, device=q_input.device
                        )
                        self._dedup_c2p = torch.zeros(
                            (max_cap,), dtype=torch.int32, device=q_input.device
                        )
                        self._dedup_ucnt = torch.zeros(
                            (1,), dtype=torch.int32, device=q_input.device
                        )
                        self._dedup_idx_out = torch.empty(
                            (max_m_cfg, 2048), dtype=torch.int32, device=q_input.device
                        )
                        self._dedup_kv_ws = torch.empty(
                            (max_cap, 1, 576), dtype=torch.bfloat16, device=q_input.device
                        )
                    _alloc_s.synchronize()
                else:
                    self._dedup_bitmap = torch.zeros(
                        ((total_slots + 31) // 32,), dtype=torch.int32, device=q_input.device
                    )
                    self._dedup_p2c = torch.zeros(
                        (total_slots,), dtype=torch.int32, device=q_input.device
                    )
                    self._dedup_c2p = torch.zeros(
                        (max_cap,), dtype=torch.int32, device=q_input.device
                    )
                    self._dedup_ucnt = torch.zeros(
                        (1,), dtype=torch.int32, device=q_input.device
                    )
                    self._dedup_idx_out = torch.empty(
                        (max_m_cfg, 2048), dtype=torch.int32, device=q_input.device
                    )
                    self._dedup_kv_ws = torch.empty(
                        (max_cap, 1, 576), dtype=torch.bfloat16, device=q_input.device
                    )
                self._dedup_ws_key = ws_key
                self._dedup_last_sig = None

            if m_q < int(os.environ.get("SGLANG_HCU_DEDUP_MLA_MIN_M", "48")):
                o, lse = flash_mla_with_kvcache(
                    q=q_input,
                    k_cache=kv_cache,
                    cache_seqlens=cache_seqlens,
                    head_dim_v=v_head_dim,
                    tile_scheduler_metadata=flashmla_metadata.flashmla_metadata,
                    num_splits=flashmla_metadata.num_splits,
                    softmax_scale=sm_scale,
                    indices=indices,
                    block_table=torch.empty(
                        (q_input.shape[0], 0), dtype=torch.int32, device=q_input.device
                    ),
                    is_fp8_kvcache=True,
                )
            else:
                flash_mla_sparse_fwd = get_flashmla_op(
                    "flash_mla_sparse_fwd", is_hcu=_is_hcu
                )
                cur_max_u = min(total_slots, m_q * 2048)
                idx_2d = indices[:, 0, :]
                idx_out_v = self._dedup_idx_out[:m_q]
                c2p_v = self._dedup_c2p[:cur_max_u]
                kv_ws_v = self._dedup_kv_ws[:cur_max_u]
                sig = (idx_2d.data_ptr(), m_q, torch.cuda.is_current_stream_capturing())
                can_reuse = (
                    bool(getattr(layer, "reuse_topk_indices", False))
                    and getattr(self, "_dedup_last_sig", None) == sig
                )
                if not can_reuse:
                    ext.dedup_prepare_and_gather(
                        kv_cache,
                        idx_2d,
                        self._dedup_bitmap,
                        self._dedup_p2c,
                        c2p_v,
                        self._dedup_ucnt,
                        idx_out_v,
                        kv_ws_v.squeeze(1),
                    )
                    self._dedup_last_sig = sig
                else:
                    ext.gather_only_dequant(
                        kv_cache,
                        c2p_v,
                        self._dedup_ucnt,
                        kv_ws_v.squeeze(1),
                    )
                o, _, lse = flash_mla_sparse_fwd(
                    q=q_input[:, 0],
                    kv=kv_ws_v,
                    indices=idx_out_v.unsqueeze(1),
                    sm_scale=sm_scale,
                    d_v=v_head_dim,
                )
                o = o.unsqueeze(1)
                lse = lse.unsqueeze(-1)
                lse_is_base2 = True
        else:
            o, lse = flash_mla_with_kvcache(
                q=q_input,
                k_cache=kv_cache,
                cache_seqlens=cache_seqlens,
                head_dim_v=v_head_dim,
                tile_scheduler_metadata=flashmla_metadata.flashmla_metadata,
                num_splits=flashmla_metadata.num_splits,
                softmax_scale=sm_scale,
                indices=indices,
                # doc says it is not used, but if pass in None then error
                block_table=torch.empty(
                    (q_input.shape[0], 0), dtype=torch.int32, device=q_input.device
                ),
                is_fp8_kvcache=True,
            )"""
    if do_decode:
        s = replace_once(s, old_mla_dec, new_mla_dec, "dsa_dedup_mla_decode")

    old_mls_pref = """        if raw_sparse_prefill_fwd is not None:
            o, _, lse = raw_sparse_prefill_fwd(
                q_input,
                kv_cache,
                indices_input,
                sm_scale,
                v_head_dim,
                # HYV4's per-head learnable attention sink: the kernel folds
                # the virtual-key logit into the online softmax denominator.
                attn_sink,
                topk_length,
            )
        else:
            o, _, lse = flash_mla_sparse_fwd(
                q=q_input,
                kv=kv_cache,
                indices=indices_input,
                sm_scale=sm_scale,
                d_v=v_head_dim,
                attn_sink=attn_sink,
                topk_length=topk_length,
            )"""
    new_mls_pref = """        _use_hcu_mls_prefill = (
            _is_hcu
            and os.environ.get("SGLANG_HCU_MLS_RESIDENT_PREFILL", "1") == "1"
            and attn_sink is None
            and v_head_dim == 512
            and q_input.ndim == 3
            and tuple(q_input.shape[1:]) == (64, 576)
            and kv_cache.ndim == 3
            and tuple(kv_cache.shape[1:]) == (1, 576)
            and 0 < kv_cache.stride(0) < 8192
            and tuple(indices_input.shape) == (num_tokens, 1, 2048)
            and q_input.dtype == kv_cache.dtype == torch.bfloat16
            and q_input.stride(-1) == kv_cache.stride(-1) == indices_input.stride(-1) == 1
        )
        _eff_topk_length = None if _use_hcu_mls_prefill else topk_length
        if raw_sparse_prefill_fwd is not None:
            o, _, lse = raw_sparse_prefill_fwd(
                q_input,
                kv_cache,
                indices_input,
                sm_scale,
                v_head_dim,
                # HYV4's per-head learnable attention sink: the kernel folds
                # the virtual-key logit into the online softmax denominator.
                attn_sink,
                _eff_topk_length,
            )
        else:
            o, _, lse = flash_mla_sparse_fwd(
                q=q_input,
                kv=kv_cache,
                indices=indices_input,
                sm_scale=sm_scale,
                d_v=v_head_dim,
                attn_sink=attn_sink,
                topk_length=_eff_topk_length,
            )"""
    if do_prefill:
        s = replace_once(s, old_mls_pref, new_mls_pref, "dsa_mls_resident_prefill")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")


def _apply_dsa_topk():
    # 4. dsa_topk_backend.py: 2-pass FP16 coarse histogram Ragged TopK
    p = target("sglang/srt/layers/attention/dsa/dsa_topk_backend.py")
    s = open(p, encoding="utf-8").read()
    old_rtk = """                return fast_topk_transform_ragged_fused(
                    score=logits,
                    lengths=lengths,
                    topk_indices_offset=topk_indices_offset,
                    topk=topk,
                    row_starts=row_starts,
                )"""
    new_rtk = """                if (
                    _is_hcu
                    and __import__("os").environ.get("SGLANG_HCU_RAGGED_TOPK_EXT", "0") == "1"
                    and topk == 2048
                    and logits.ndim == 2
                    and logits.dtype == torch.float32
                    and logits.stride(1) == 1
                    and lengths.dtype == torch.int32
                    and lengths.is_contiguous()
                ):
                    from sglang.srt.hcu_w4a8_ext_loader import get_hcu_w4a8_ext
                    return get_hcu_w4a8_ext().ragged_topk_2048(
                        logits,
                        lengths,
                        topk_indices_offset.contiguous() if topk_indices_offset is not None else None,
                        row_starts.contiguous() if row_starts is not None else None,
                    )
                return fast_topk_transform_ragged_fused(
                    score=logits,
                    lengths=lengths,
                    topk_indices_offset=topk_indices_offset,
                    topk=topk,
                    row_starts=row_starts,
                )"""
    s = replace_once(s, old_rtk, new_rtk, "dsa_ragged_topk_ext")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")


def _apply_prefill_megamoe_and_fusion():
    # 5. megamoe/w4a8.py: fast HIP stage_w4a8_6144_k8 + zero-host-sync device_rows
    p = target("megamoe/w4a8.py")
    s = open(p, encoding="utf-8").read()
    s = replace_once(
        s,
        "    if (x.dtype == torch.bfloat16 and fused_shape and x.is_contiguous()\n            and ids.is_contiguous() and weights.is_contiguous()):\n        from ._w4a8_staging import stage_inputs\n        stage_inputs(x, ids, weights, buffer)",
        '    if (x.dtype == torch.bfloat16 and hidden == 6144 and ids.shape[1] == 8\n            and os.environ.get("SGLANG_HCU_HIP_STAGE_W4A8", "1") == "1"\n            and x.is_contiguous() and ids.is_contiguous() and weights.is_contiguous()\n            and ids.dtype in (torch.int32, torch.int64) and weights.dtype == torch.float32\n            and buffer.topk_idx.dtype == torch.int32 and buffer.topk_weights.dtype == torch.float32):\n        from sglang.srt.hcu_w4a8_ext_loader import get_hcu_w4a8_ext\n        get_hcu_w4a8_ext().stage_w4a8_6144_k8(x, ids, weights, buffer.x, buffer.x_sf, buffer.topk_idx, buffer.topk_weights)\n    elif (x.dtype == torch.bfloat16 and fused_shape and x.is_contiguous()\n            and ids.is_contiguous() and weights.is_contiguous()):\n        from ._w4a8_staging import stage_inputs\n        stage_inputs(x, ids, weights, buffer)',
        "megamoe_hip_stage_w4a8",
    )
    s = replace_once(
        s,
        '    rank_partials = (p.num_topk == 6 and combine_group_map is None and\n                     os.environ.get("MEGAMOE_W4A8_RANK_PARTIALS", "1") == "1")',
        '    rank_partials = (p.num_topk in (6, 8) and combine_group_map is None and\n                     os.environ.get("MEGAMOE_W4A8_RANK_PARTIALS", "1") == "1")',
        "megamoe_graph_rank_partials_topk8",
    )
    s = replace_once(
        s,
        "    if rank_partials:\n        w4a8_ext.scatter_rank_partials(\n            p.buffer, inverse, route_weights, down_w, *args\n        )",
        "    if rank_partials:\n        w4a8_ext.scatter_rank_partials(\n            p.buffer, inverse, route_weights, down_w, *args, scan_tokens=barrier_capacity\n        )",
        "megamoe_graph_scatter_rank_partials_scan_tokens",
    )
    s = replace_once(
        s,
        '    w4a8_ext.combine_routes(\n        p.buffer, combine_group_map, y, *args,\n        os.environ.get("MEGAMOE_W4A8_COMPACT_COMBINE", "1") == "1", rank_partials)',
        '    w4a8_ext.combine_routes(\n        p.buffer, combine_group_map, y, *args,\n        os.environ.get("MEGAMOE_W4A8_COMPACT_COMBINE", "1") == "1", rank_partials,\n        barrier_capacity)',
        "megamoe_graph_combine_scan_tokens",
    )
    s = replace_once(
        s,
        "    need_rows = _w4a8_max_workspace_rows(\n        ranks, tokens, p.num_topk, local_experts, alignment\n    )",
        '    _graph_row_tokens = barrier_capacity if os.environ.get("SGLANG_ALLOW_MEGAMOE_DECODE_GRAPH", "0") == "1" else tokens\n    need_rows = _w4a8_max_workspace_rows(\n        ranks, _graph_row_tokens, p.num_topk, local_experts, alignment\n    )',
        "megamoe_graph_dp_safe_rows",
    )
    old_mm_sync = """        if activation_clamp is not None:
            device_rows = True
        # Each peer contributes up to scan_tokens tokens. Balanced EP rows
        # are about ranks * scan_tokens * topk / ranks, i.e. scan * topk.
        # This expected floor is still not a bound for skewed routing.
        expected = max(
            alignment * 64,
            scan_tokens * p.num_topk,
        )
        soft_floor = min(worst, expected + local_experts * alignment)
        prev_scan = getattr(p, "_w4a8_last_scan_tokens", None)
        scan_jump = prev_scan is not None and scan_tokens > max(prev_scan * 2, prev_scan + 512)
        p._w4a8_last_scan_tokens = scan_tokens
        # Keep scan_jump .item() — dropping it inflated barrier more than it saved.
        # Measured path launches near active (not soft_floor). Estimate path uses
        # 2× the last measured rows so a hotter layer still fits.
        if est is None or scan_jump:
            active = int(offsets[-1].item())
            p._w4a8_launch_rows_est = active
            launch_rows = _quantum_rows(max(active + 8 * alignment, alignment * 64))
        else:
            launch_rows = _quantum_rows(
                max(int(est * 2) + 4 * alignment, soft_floor))"""
    new_mm_sync = """        if activation_clamp is not None or os.environ.get("MEGAMOE_W4A8_DEVICE_ROWS", "0") == "1":
            device_rows = True
        expected = max(
            alignment * 64,
            scan_tokens * p.num_topk,
        )
        soft_floor = min(worst, expected + local_experts * alignment)
        prev_scan = getattr(p, "_w4a8_last_scan_tokens", None)
        scan_jump = prev_scan is not None and scan_tokens > max(prev_scan * 2, prev_scan + 512)
        p._w4a8_last_scan_tokens = scan_tokens
        if os.environ.get("MEGAMOE_W4A8_NO_SCAN_SYNC", "0") == "1" and device_rows:
            if est is None or scan_jump:
                launch_rows = _quantum_rows(min(worst, max(soft_floor * 2, alignment * 64)))
            else:
                launch_rows = _quantum_rows(
                    max(int(est * 1.5) + 4 * alignment, soft_floor))
        elif est is None or scan_jump:
            active = int(offsets[-1].item())
            p._w4a8_launch_rows_est = active
            launch_rows = _quantum_rows(max(active + 8 * alignment, alignment * 64))
        else:
            launch_rows = _quantum_rows(
                max(int(est * 2) + 4 * alignment, soft_floor))"""
    s = replace_once(s, old_mm_sync, new_mm_sync, "megamoe_device_rows_sync")

    old_mm_act = """        if device_rows:
            from lightop import fuse_silu_mul_clamp_quant_ep
            fuse_silu_mul_clamp_quant_ep(
                gate_up_w.unsqueeze(0), float(activation_clamp), offsets[-1:],
                expect_m=min(launch_rows, 4096), output=act_w.unsqueeze(0),
                scales=act_scale_w.unsqueeze(0))"""
    new_mm_act = """        if device_rows and activation_clamp is not None:
            from lightop import fuse_silu_mul_clamp_quant_ep
            fuse_silu_mul_clamp_quant_ep(
                gate_up_w.unsqueeze(0), float(activation_clamp), offsets[-1:],
                expect_m=min(launch_rows, 4096), output=act_w.unsqueeze(0),
                scales=act_scale_w.unsqueeze(0))
        elif device_rows:
            from lightop import fuse_silu_mul_quant as _fuse_silu_mul_quant_dev
            _fuse_silu_mul_quant_dev(
                gate_up_w,
                num_local_tokens_tensor=offsets[-1:],
                expect_m=min(launch_rows, max(4096, scan_tokens * p.num_topk)),
                output=act_w,
                scales=act_scale_w,
            )"""
    s = replace_once(s, old_mm_act, new_mm_act, "megamoe_device_rows_silu")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")

    # 6. mega_moe.py: graph overlap gate + fused stage graph
    p = target("sglang/srt/layers/moe/mega_moe.py")
    s = open(p, encoding="utf-8").read()
    s = replace_once(
        s,
        "        and (get_is_capture_mode() or eager_w4a8_overlap)",
        '        and ((get_is_capture_mode() and os.getenv("SGLANG_MEGAMOE_GRAPH_OVERLAP", "0") == "1") or eager_w4a8_overlap)',
        "mega_moe_graph_overlap_gate",
    )
    s = replace_once(
        s,
        "        if not is_graph_capture:\n            _stage_w4a8_inputs(hidden_states, topk_ids, topk_weights, buf)",
        '        if not is_graph_capture or os.getenv("SGLANG_MEGAMOE_FUSED_STAGE_GRAPH", "1") == "1":\n            _stage_w4a8_inputs(hidden_states, topk_ids, topk_weights, buf)',
        "mega_moe_fused_stage_graph",
    )
    s = replace_once(
        s,
        '    if not args.disable_cuda_graph:\n        raise ValueError("W4A8 MegaMoE prefill currently requires --disable-cuda-graph")',
        '    if not args.disable_cuda_graph and os.getenv("SGLANG_ALLOW_MEGAMOE_DECODE_GRAPH", "0") != "1":\n        raise ValueError("W4A8 MegaMoE prefill currently requires --disable-cuda-graph")',
        "mega_moe_allow_decode_graph",
    )
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")

    # 7. glm_prefill_kv_fusion.py: env-gated PD prefill KV fusion switch (default 0)
    p = target("sglang/srt/models/deepseek_common/glm_prefill_kv_fusion.py")
    s = open(p, encoding="utf-8").read()
    s = replace_once(
        s,
        "        and pool.layer_transfer_counter is None",
        '        and (pool.layer_transfer_counter is None or __import__("os").environ.get("SGLANG_GLM_ALLOW_PD_FUSED_KV", "0") == "1")',
        "glm_prefill_pd_fused_kv",
    )
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")


def _apply_decode_disagg():
    # 8. batch_result_processor.py: prompt radix donation on quick-finish prebuilt requests
    p = target("sglang/srt/managers/scheduler_components/batch_result_processor.py")
    s = open(p, encoding="utf-8").read()
    old_brp = """            if req.finished():
                req.time_stats.set_quick_finish_time()
                if get_memory().enable_hisparse:
                    self.hisparse_coordinator.request_finished(req)
                release_kv_cache(req, self.tree_cache)"""
    new_brp = """            if req.finished():
                req.time_stats.set_quick_finish_time()
                if get_memory().enable_hisparse:
                    self.hisparse_coordinator.request_finished(req)
                self._maybe_insert_dsv4_decode_radix_prompt(req)
                release_kv_cache(req, self.tree_cache)"""
    s = replace_once(s, old_brp, new_brp, "brp_prebuilt_radix_insert")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")

    # 9. decode.py + prefill.py: optional env-gated DSA delta state transfer (default 0)
    p = target("sglang/srt/disaggregation/decode.py")
    s = open(p, encoding="utf-8").read()
    old_dec_dsa = """            payloads = {
                StateType.MAMBA: _mamba_payload,
                StateType.SWA: _swa_payload,
                StateType.DSA: _full_kv_pages_payload,"""
    new_dec_dsa = """            def _dsa_kv_pages_payload():
                start = (
                    total_prefix_len
                    if self._uses_dsa_decode_radix_cache()
                    and __import__("os").environ.get("SGLANG_HCU_DSA_DELTA_STATE", "0") == "1"
                    else 0
                )
                kv_indices_dsa = self.req_to_token_pool.req_to_token[
                    decode_req.req.req_pool_idx, start:seq_len
                ]
                device_page_size = self.token_to_kv_pool.page_size
                return kv_to_page_indices(kv_indices_dsa, device_page_size)

            payloads = {
                StateType.MAMBA: _mamba_payload,
                StateType.SWA: _swa_payload,
                StateType.DSA: _dsa_kv_pages_payload,"""
    s = replace_once(s, old_dec_dsa, new_dec_dsa, "decode_dsa_delta_state")
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")


def _apply_prefill_disagg_and_qcat():
    p = target("sglang/srt/disaggregation/prefill.py")
    s = open(p, encoding="utf-8").read()
    old_pre_dsa = """                payloads.update(
                    {
                        StateType.MAMBA: _mamba_payload,
                        StateType.SWA: _swa_payload,
                        StateType.DSA: _full_kv_pages_payload,"""
    new_pre_dsa = """                def _dsa_kv_pages_payload():
                    start = (
                        int(req.disagg_decode_prefix_len or 0)
                        if __import__("os").environ.get("SGLANG_HCU_DSA_DELTA_STATE", "0") == "1"
                        else 0
                    )
                    kv_indices_dsa = self.req_to_token_pool.req_to_token[
                        req.req_pool_idx, start:seq_len
                    ]
                    return kv_to_page_indices(kv_indices_dsa, page_size)

                payloads.update(
                    {
                        StateType.MAMBA: _mamba_payload,
                        StateType.SWA: _swa_payload,
                        StateType.DSA: _dsa_kv_pages_payload,"""
    s = replace_once(s, old_pre_dsa, new_pre_dsa, "prefill_dsa_delta_state")

    old_pre_loop = """            self.waiting_queue.extend(
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
            )

            # Get the next batch to run"""
    new_pre_loop = """            self.waiting_queue.extend(
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
            )
            _coal_iters = int(__import__("os").environ.get("SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS", "0"))
            if (
                _coal_iters > 0
                and self.chunked_req is None
                and self.running_batch.is_empty()
                and getattr(self, "last_batch", None) is None
                and 0 < len(self.waiting_queue) < 8
                and (
                    len(self.disagg_prefill_bootstrap_queue.queue) > 0
                    or len(self.waiting_queue[0].origin_input_ids) >= 16384
                )
            ):
                for _ci in range(_coal_iters):
                    time.sleep(0.002)
                    _more_reqs = self.request_receiver.recv_requests()
                    self.process_input_requests(_more_reqs)
                    self.waiting_queue.extend(
                        self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
                    )
                    if len(self.waiting_queue) >= 8:
                        break
                    if _ci >= 1 and len(self.disagg_prefill_bootstrap_queue.queue) == 0:
                        break

            # Get the next batch to run"""
    if s.count(old_pre_loop) != 2:
        raise RuntimeError(
            f"[prefill_bootstrap_coalesce] expected 2 matches, got {s.count(old_pre_loop)}"
        )
    s = s.replace(old_pre_loop, new_pre_loop, 2)
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")

    # 10. forward_mla_rocm.py: unlock zero-copy _hcu_q_all + rope_qout on CP Prefill
    p = target("sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py")
    s = open(p, encoding="utf-8").read()
    s = replace_once(
        s,
        '                    and not dsa_use_prefill_cp(forward_batch)\n                    and not mla_use_prefill_cp(forward_batch)\n                    and os.environ.get("SGLANG_HCU_MLA_QCAT", "0") == "1"',
        '                    and (not dsa_use_prefill_cp(forward_batch) or os.environ.get("SGLANG_HCU_MLA_QCAT_CP", "0") == "1")\n                    and not mla_use_prefill_cp(forward_batch)\n                    and os.environ.get("SGLANG_HCU_MLA_QCAT", "0") == "1"',
        "forward_mla_rocm_qcat_cp",
    )
    open(p, "w", encoding="utf-8").write(s)
    py_compile.compile(p, doraise=True)
    print(f"[apply] patched {os.path.relpath(p, PURELIB)}")


def verify_all(scope: str = "all"):
    assert scope in ("all", "prefill", "decode"), f"Invalid scope: {scope}"
    do_prefill = scope in ("all", "prefill")
    do_decode = scope in ("all", "decode")

    checks = [
        (LOADER_REL, "get_hcu_w4a8_ext"),
        ("sglang/srt/layers/attention/dsa/dsa_topk_backend.py", "SGLANG_HCU_RAGGED_TOPK_EXT"),
    ]
    if do_decode:
        checks.extend([
            ("sglang/srt/speculative/draft_lm_head_vp.py", "(19360, 6144): (2, 2, 1)"),
            ("sglang/srt/layers/moe/token_dispatcher/deepep.py", "SGLANG_DEEPEP_ZERO_COPY_COMBINE"),
            ("sglang/srt/layers/moe/ep_moe/layer.py", "_cand.is_contiguous()"),
            ("sglang/srt/layers/attention/dsa_backend.py", "SGLANG_HCU_DEDUP_MLA_DECODE"),
        ])
    if do_prefill:
        checks.extend([
            ("sglang/srt/layers/attention/dsa_backend.py", "SGLANG_HCU_COMPACT_KV_LAYER_SPLIT"),
            ("sglang/srt/layers/attention/dsa_backend.py", "SGLANG_HCU_MLS_RESIDENT_PREFILL"),
            ("megamoe/w4a8.py", "stage_w4a8_6144_k8"),
            ("sglang/srt/layers/moe/mega_moe.py", "SGLANG_MEGAMOE_FUSED_STAGE_GRAPH"),
            ("sglang/srt/disaggregation/prefill.py", "SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS"),
            ("sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py", "SGLANG_HCU_MLA_QCAT_CP"),
        ])

    fail = 0
    for rel, marker in checks:
        p = target(rel)
        if not os.path.isfile(p):
            print(f"[FAIL] missing {rel}")
            fail += 1
            continue
        txt = open(p, encoding="utf-8").read()
        if marker not in txt:
            print(f"[FAIL] marker {marker!r} missing in {rel}")
            fail += 1
        else:
            py_compile.compile(p, doraise=True)
    if fail:
        sys.exit(f"verify fail={fail}")
    print(f"verify fail=0 ({len(checks)} patch checks passed, scope={scope})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--apply", action="store_true")
    g.add_argument("--revert", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument(
        "--scope",
        choices=("all", "prefill", "decode"),
        default="all",
        help="INT4 patch scope: all (default), prefill, or decode",
    )
    ap.add_argument(
        "--remove-ext",
        action="store_true",
        help="Also remove hcu_w4a8_ext.so from site-packages on --revert",
    )
    args = ap.parse_args()
    if args.apply:
        apply_all(scope=args.scope)
    elif args.revert:
        restore_from_backups(remove_ext=args.remove_ext)
    else:
        verify_all(scope=args.scope)
