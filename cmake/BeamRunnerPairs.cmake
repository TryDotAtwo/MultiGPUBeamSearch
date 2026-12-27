# Unix Makefiles may serialize independent top-level goals. A single goal
# lets the generator schedule both consumers of beam_cuda in the same DAG.
function(beam_runner_pair runner helper)
    set(pair "${runner}__${helper}")
    add_custom_target(${pair})
    add_dependencies(${pair} ${runner} ${helper})
endfunction()

beam_runner_pair(production_runner stream1_native_mlp_benchmark)
beam_runner_pair(production_runner_libtorch_stream1 stream1_libtorch_mlp_benchmark)
beam_runner_pair(production_runner_libtorch_stream1 stream1_ensemble_benchmark)
