#include "models.h"
#include "llama-atomic.h"
#include "llama-memory-contract.h"
#include "llama-expert-executor.h"
#include "llama-expert-acceleration.h"

#include "llama-inkling-cuda-profile.h"

#include <cstdlib>
#include <cstring>

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, 0);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }

    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;
    if (expert_executor && n_tokens <= 8 && n_outputs == n_tokens) {
        const char * rel_mask = std::getenv("LLAMA_EXPERIMENTAL_INKLING_REL_MASK");
        const char * convolution = std::getenv("LLAMA_EXPERIMENTAL_INKLING_CONV_RESIDUAL");
        const char * clip = std::getenv("LLAMA_EXPERIMENTAL_INKLING_CLIP");
        const bool use_rel = cparams.flash_attn && rel_mask && std::strcmp(rel_mask, "1") == 0;
        const bool use_conv = convolution && std::strcmp(convolution, "1") == 0;
        const bool use_clip = clip && std::strcmp(clip, "1") == 0;
        const auto device = model.dev_output();
        const char * control = std::getenv("LLAMA_EXPERIMENTAL_INKLING_CONTROL");
        const bool use_control = n_tokens == 4 && model.devices.size() == 1 &&
                model.n_gpu_layers() > hparams.n_layer_all && !llama_expert_acceleration_off() &&
                (!control || std::strcmp(control, "1") == 0);
        if ((use_rel || use_conv || use_clip || use_control) &&
                device && std::strcmp(ggml_backend_dev_name(device), "MTL0") == 0) {
            const auto reg = ggml_backend_dev_backend_reg(device);
            if (use_control) {
                control_kernel = reinterpret_cast<decltype(control_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_inkling_control_v1"));
            }
            if (use_rel) {
                rel_mask_kernel = reinterpret_cast<decltype(rel_mask_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_inkling_rel_mask_v1"));
            }
            if (use_conv) {
                conv_residual_kernel = reinterpret_cast<decltype(conv_residual_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_inkling_conv_residual_v1"));
            }
            if (use_clip) {
                clip_kernel = reinterpret_cast<decltype(clip_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_inkling_clip_v1"));
            }
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                auto backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(backend) == device) { inkling_dense_backend = backend; break; }
            }
        }
    }

    if (n_tokens <= 8 && n_outputs == n_tokens && cparams.flash_attn && ubatch.n_seqs == 1 &&
            expert_executor && llama_atomic_spark_nvfp4_target(&model)) {
        const char * mode = std::getenv("LLAMA_EXPERIMENTAL_SPARK_VERIFY");
        const char * streamed = std::getenv("LLAMA_EXPERIMENTAL_SPARK_STREAM_VERIFY");
        // These dense operators do not read expert weights.
        if (mode && std::strcmp(mode, "1") == 0 && (expert_executor->inkling_all_resident() ||
                (streamed && std::strcmp(streamed, "1") == 0 && expert_executor->inkling_core_layer(start)))) {
            const auto device = model.dev_output();
            const auto reg = ggml_backend_dev_backend_reg(device);
            depth_kernel = reinterpret_cast<decltype(depth_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_depth"));
            control_kernel = reinterpret_cast<decltype(control_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_inkling_control_v1"));
            conv_residual_kernel = reinterpret_cast<decltype(conv_residual_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_inkling_conv_residual_v1"));
            rel_mask_kernel = reinterpret_cast<decltype(rel_mask_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_inkling_rel_mask_v1"));
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                auto backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(backend) == device) { inkling_dense_backend = backend; break; }
            }
        }
    }

    if (expert_executor && cparams.flash_attn && ubatch.n_seqs == 1 && n_tokens <= 1024 &&
            (n_tokens >= 512 || inkling_dense_backend) && llama_atomic_spark_nvfp4_target(&model)) {
        const char * mode = std::getenv("LLAMA_EXPERIMENTAL_SPARK_ATTENTION");
        const auto device = model.dev_output();
        if (mode && std::strcmp(mode, "1") == 0 && device && model.devices.size() == 1 &&
                model.n_gpu_layers() > hparams.n_layer_all) {
            const auto reg = ggml_backend_dev_backend_reg(device);
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                auto backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(backend) != device) { continue; }
                clip_kernel = reinterpret_cast<decltype(clip_kernel)>(
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_inkling_clip_v1"));
                rel_mask_kernel = reinterpret_cast<decltype(rel_mask_kernel)>(
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_inkling_rel_mask_v1"));
                inkling_dense_backend = backend;
                break;
            }
        }
    }

#if defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
    static const bool enable_target = [] {
        const char * mode = std::getenv("LLAMA_EXPERIMENTAL_SPARK_TARGET_FUSION");
        return mode && std::strcmp(mode, "1") == 0;
    }();
    if (enable_target && n_tokens == 1 && n_outputs == 1 && ubatch.n_seqs == 1 && cparams.n_rs_seq == 0 &&
            cparams.flash_attn && !cparams.cb_eval && expert_executor && model.memory_contract &&
            model.memory_contract->discrete.unified && !model.memory_contract->inkling_dspark_target &&
            model.ftype() == LLAMA_FTYPE_MOSTLY_NVFP4 && model.devices.size() == 1 &&
            model.n_gpu_layers() > hparams.n_layer_all && expert_executor->inkling_all_resident()) {
        const auto device = model.dev_output();
        for (int i = 0; device && i < ggml_backend_sched_get_n_backends(sched); ++i) {
            auto backend = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(backend) != device) { continue; }
            const auto reg = ggml_backend_dev_backend_reg(device);
            const auto control = reinterpret_cast<decltype(control_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_target_control_v1"));
            const auto mask = reinterpret_cast<decltype(rel_mask_kernel)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_target_rel_mask_v1"));
            const auto pack = reinterpret_cast<decltype(target_pack)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_target_pack_v1"));
            const auto conv = reinterpret_cast<decltype(target_conv)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_spark_target_conv_v1"));
            if (control && mask && pack && conv) {
                control_kernel = control;
                rel_mask_kernel = mask;
                target_pack = pack;
                target_conv = conv;
                inkling_dense_backend = backend;
            }
            break;
        }
    }
#endif

#ifdef __linux__
    if (!model.memory_contract && n_tokens == 5 && n_outputs == 5 && ubatch.n_seqs == 1 &&
            cparams.embeddings_layer_inp.size() > 48 && cparams.embeddings_layer_inp[5] &&
            cparams.embeddings_layer_inp[23] && cparams.embeddings_layer_inp[41] && cparams.embeddings_layer_inp[48] &&
            model.devices.size() == 1 && model.n_gpu_layers() > hparams.n_layer_all &&
            llama_inkling_ada_device(model.dev_output()) && !cparams.cb_eval) {
        const char * mode = std::getenv("LLAMA_EXPERIMENTAL_SPARK_FIVE_CONTROL");
        if (!mode || std::strcmp(mode, "1") == 0) {
            const auto dev = model.dev_output();
            const auto reg = ggml_backend_dev_backend_reg(dev);
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                const auto backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(backend) != dev) { continue; }
                control_kernel = reinterpret_cast<decltype(control_kernel)>(
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_inkling_five_control_v1"));
                if (control_kernel) { inkling_dense_backend = backend; }
                break;
            }
        }
    }
#endif

    auto * cur = build_inputs();
    // Keep the short verification graph and its scratch reservation on the decode path.
    if (expert_executor && n_tokens >= 128 && n_tokens <= 1024 && n_tokens % 16 == 0 &&
            ubatch.n_seqs == 1 && cparams.flash_attn && model.dev_output() &&
            model.devices.size() == 1 && model.n_gpu_layers() > hparams.n_layer_all) {
        const char * enabled = std::getenv("LLAMA_EXPERIMENTAL_INKLING_PREFILL_ATTN");
        if (enabled && std::strcmp(enabled, "1") == 0) {
            const auto device = model.dev_output();
            const auto reg = ggml_backend_dev_backend_reg(device);
            const auto create = reinterpret_cast<decltype(inp->prefill_attention.create)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_inkling_prefill_attention_v1"));
            if (create) {
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                    auto backend = ggml_backend_sched_get_backend(sched, i);
                    if (ggml_backend_get_device(backend) != device) { continue; }
                    inkling_dense_backend = backend;
                    rel_mask_kernel = reinterpret_cast<decltype(rel_mask_kernel)>(
                            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_inkling_rel_mask_v1"));
                    inp->prefill_attention = {backend, create};
                    break;
                }
            }
        }
    }
    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < start; ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
        }
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            // Draft features are indexed in execution order, independently of KV slots.
            const int visit = ip + int(pass)*(end - start);
            if (cparams.embeddings_layer_inp[visit]) {
                res->t_layer_inp[visit] = cur;
            }
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        const int visit = il + int(m.n_passes - 1)*(end - start);
        if (cparams.embeddings_layer_inp[visit]) {
            res->t_layer_inp[visit] = cur;
        }
        cur = build_layer(il, il, cur, blocks);
    }
    build_output(cur, blocks);
}
