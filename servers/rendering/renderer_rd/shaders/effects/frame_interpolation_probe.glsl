#[compute]

#version 450

#VERSION_DEFINES

// Simple stand-in for MetalFX, only meant to check the surrounding code on other drivers.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_color;
layout(set = 0, binding = 1) uniform sampler2D source_prev_color;
layout(set = 0, binding = 2) uniform sampler2D source_velocity;
layout(rgba8, set = 1, binding = 0) uniform restrict writeonly image2D dest_color;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	int warp;
	int pad;
}
params;

void main() {
	ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pos, params.size))) {
		return;
	}

	vec2 uv = (vec2(pos) + 0.5) / vec2(params.size);
	vec2 velocity = params.warp != 0 ? textureLod(source_velocity, uv, 0.0).rg : vec2(0.0);

	vec4 color = textureLod(source_color, uv - velocity * 0.5, 0.0);
	vec4 prev_color = textureLod(source_prev_color, uv + velocity * 0.5, 0.0);
	imageStore(dest_color, pos, mix(prev_color, color, 0.5));
}
