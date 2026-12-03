#version 450
layout(location = 0) in vec3 inPosition;
layout(std140, set = 0, binding = 3) uniform ShadowUniforms {
    mat4 sunViewProjection;
    mat4 spotViewProjection;
    uvec4 flags;
    vec4 parameters;
} shadows;
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specularColor;
    vec4 materialParameters;
} object;
layout(push_constant) uniform ShadowPass {
    layout(offset = 48) uint lightIndex;
} pass;
void main() {
    mat4 viewProjection = pass.lightIndex == 0u ? shadows.sunViewProjection : shadows.spotViewProjection;
    gl_Position = viewProjection * object.model * vec4(inPosition, 1.0);
}
