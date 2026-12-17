#include "application.hpp"
#include "math.hpp"

#include <imgui.h>
#include <GLFW/glfw3.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace application {

struct Vertex {
    float pos[3];
    float normal[3];
    float uv[2];
};

struct SceneUniforms {
    math::Mat4 viewProjection;
    math::Mat4 shadowProjection;
    float cameraPosition[3];
    uint32_t pointLightCount;
    float directionalLightDirection[3];
    uint32_t spotLightCount;
    float directionalLightColor[3];
    float pad0;
    float ambientLight[3];
    float pad1;
};

struct ModelUniform {
    math::Mat4 model;
    float specular[3];
    float alpha;
};

struct PushConsts {
    uint32_t effect;
    float time;
};

struct PointLightGpu {
    float position[3];
    float pad0;
    float color[3];
    float pad1;
};

struct SpotLightGpu {
    float position[3];
    float innerCos;
    float direction[3];
    float outerCos;
    float color[3];
    float pad0;
};

static_assert(sizeof(SceneUniforms) == 192, "SceneUniforms must match std140 layout");
static_assert(sizeof(ModelUniform) == 80, "ModelUniform must match std140 layout");
static_assert(sizeof(PointLightGpu) == 32, "PointLightGpu must match std430 layout");
static_assert(sizeof(SpotLightGpu) == 48, "SpotLightGpu must match std430 layout");
static_assert(sizeof(PushConsts) == 8, "PushConsts must match push constant block");

struct PointLightState {
    float position[3] = { 0.0f, 2.0f, 0.0f };
    float color[3] = { 1.0f, 1.0f, 1.0f };
    float intensity = 5.0f;
};

struct SpotLightState {
    float position[3] = { 0.0f, 3.0f, 0.0f };
    float direction[3] = { 0.0f, -1.0f, 0.0f };
    float color[3] = { 1.0f, 1.0f, 1.0f };
    float intensity = 20.0f;
    float innerAngle = 15.0f;
    float outerAngle = 25.0f;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    void* mapped = nullptr;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
};

struct MeshRange {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    int32_t vertexOffset = 0;
};

constexpr uint32_t kMaxPointLights = 64;
constexpr uint32_t kMaxSpotLights = 64;
constexpr uint32_t kShadowMapSize = 4096;
constexpr float kSunDistance = 20.0f;
constexpr uint32_t kCubeObject = 0;
constexpr uint32_t kFloorObject = 1;
constexpr uint32_t kBackWallObject = 2;
constexpr uint32_t kLeftWallObject = 3;
constexpr uint32_t kRightWallObject = 4;
constexpr uint32_t kObjectCount = 5;

constexpr uint32_t kCubeTexture = 0;
constexpr uint32_t kFloorTexture = 1;
constexpr uint32_t kWallTexture = 2;
constexpr uint32_t kTextureCount = 3;
constexpr const char* kTexturePaths[kTextureCount] = {
    "textures/albedo.jpg",
    "textures/albedo_2.jpg",
    "textures/ha-ha.jpg"
};
constexpr const char* kTextureNames[kTextureCount] = { "albedo", "albedo_2", "haha" };

namespace {
    MeshRange cubeMesh;
    MeshRange floorMesh;
    MeshRange wallMesh;

    Buffer vertexBuffer;
    Buffer indexBuffer;
    Buffer sceneBuffer;
    Buffer modelBuffer;
    Buffer pointLightBuffer;
    Buffer spotLightBuffer;
    VkDeviceSize modelStride = 0;

    Texture textures[kTextureCount];

    Buffer shadowBuffer;
    VkFormat shadowFormat = VK_FORMAT_UNDEFINED;
    VkImage shadowImage;
    VmaAllocation shadowAllocation;
    VkImageView shadowView;
    VkSampler shadowSampler;
    VkCommandPool uploadCommandPool;

    VkDescriptorSetLayout sceneSetLayout;
    VkDescriptorSetLayout modelSetLayout;
    VkDescriptorPool descriptorPool;
    VkDescriptorSet sceneDescriptorSet;
    VkDescriptorSet shadowSceneDescriptorSet;
    VkDescriptorSet modelDescriptorSets[kTextureCount];

    VkPipelineLayout pipelineLayout;
    VkPipeline graphicsPipeline;
    VkPipeline shadowPipeline;

    VkShaderModule vertShaderModule;
    VkShaderModule fragShaderModule;
    VkShaderModule shadowVertShaderModule;

    // 1.1
    int projectionMode = 1;

    // 1.2
    float cubePosition[3] = { 0.0f, 0.0f, 0.0f };
    float cubeRotation[3] = { 0.0f, 0.0f, 0.0f };
    float cubeScale[3]    = { 1.0f, 1.0f, 1.0f };

    // 1.3
    bool is_animation_paused = false;
    float anim_accumulated_time = 0.0f;
    float animation_speed = 1.0f;
    float trajectory_radius = 1.0f;
    int trajectory_type = 0;

    // 2.1
    float cameraPosition[3] = { 0.0f, 2.0f, 6.0f };
    float cameraRotation[3] = { -18.0f, 0.0f, 0.0f };
    float cameraFov = 45.0f;

    // 2.2
    float ambientColor[3] = { 1.0f, 1.0f, 1.0f };
    float ambientIntensity = 0.1f;
    float directionalDirection[3] = { -0.4f, -1.0f, -0.6f };
    float directionalColor[3] = { 1.0f, 1.0f, 1.0f };
    float directionalIntensity = 1.0f;

    // 2.3
    float materialSpecular[3] = { 1.0f, 1.0f, 1.0f };
    float materialShininess = 32.0f;

    // 2.4
    std::vector<PointLightState> pointLights;

    // 2.5
    std::vector<SpotLightState> spotLights;

    // 3.1
    bool showFloor = true;
    bool showWalls = true;
    bool wallEffect = true;
    int cubeTextureIndex = kCubeTexture;
    int floorTextureIndex = kFloorTexture;
    int wallTextureIndex = kWallTexture;
    float effectTime = 0.0f;

    // 4.1
    float shadowArea = 10.0f;
    float shadowBiasConstant = 1.25f;
    float shadowBiasSlope = 1.0f;
}

MeshRange addProceduralCube(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
    MeshRange range;
    range.firstIndex = (uint32_t)indices.size();
    range.vertexOffset = (int32_t)vertices.size();

    const float normals[6][3] = {
        { 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, -1.0f },
        { 1.0f, 0.0f, 0.0f }, { -1.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f }, { 0.0f, -1.0f, 0.0f }
    };
    const float corners[4][2] = { { -1.0f, -1.0f }, { 1.0f, -1.0f }, { 1.0f, 1.0f }, { -1.0f, 1.0f } };

    for (int f = 0; f < 6; ++f) {
        const float* n = normals[f];
        bool vertical = std::fabs(n[1]) > 0.5f;
        const float ref[3] = { 0.0f, vertical ? 0.0f : 1.0f, vertical ? 1.0f : 0.0f };
        const float u[3] = {
            ref[1] * n[2] - ref[2] * n[1],
            ref[2] * n[0] - ref[0] * n[2],
            ref[0] * n[1] - ref[1] * n[0]
        };
        const float w[3] = {
            n[1] * u[2] - n[2] * u[1],
            n[2] * u[0] - n[0] * u[2],
            n[0] * u[1] - n[1] * u[0]
        };

        uint16_t base = static_cast<uint16_t>(vertices.size() - range.vertexOffset);
        for (int c = 0; c < 4; ++c) {
            Vertex v;
            for (int k = 0; k < 3; ++k) {
                v.pos[k] = 0.5f * (n[k] + corners[c][0] * u[k] + corners[c][1] * w[k]);
                v.normal[k] = n[k];
            }
            v.uv[0] = (corners[c][0] + 1.0f) * 0.5f;
            v.uv[1] = (1.0f - corners[c][1]) * 0.5f;
            vertices.push_back(v);
        }
        const uint16_t faceIndices[6] = { 0, 1, 2, 2, 3, 0 };
        for (uint16_t i : faceIndices) {
            indices.push_back(base + i);
        }
    }

    range.indexCount = (uint32_t)indices.size() - range.firstIndex;
    return range;
}

MeshRange addProceduralPlane(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices, float uvTiling) {
    MeshRange range;
    range.firstIndex = (uint32_t)indices.size();
    range.vertexOffset = (int32_t)vertices.size();

    const float corners[4][2] = { { -1.0f, -1.0f }, { -1.0f, 1.0f }, { 1.0f, 1.0f }, { 1.0f, -1.0f } };
    for (int c = 0; c < 4; ++c) {
        Vertex v;
        v.pos[0] = 0.5f * corners[c][0];
        v.pos[1] = 0.0f;
        v.pos[2] = 0.5f * corners[c][1];
        v.normal[0] = 0.0f; v.normal[1] = 1.0f; v.normal[2] = 0.0f;
        v.uv[0] = (corners[c][0] + 1.0f) * 0.5f * uvTiling;
        v.uv[1] = (corners[c][1] + 1.0f) * 0.5f * uvTiling;
        vertices.push_back(v);
    }
    const uint16_t planeIndices[6] = { 0, 1, 2, 2, 3, 0 };
    for (uint16_t i : planeIndices) {
        indices.push_back(i);
    }

    range.indexCount = 6;
    return range;
}

void normalizeDirection(const float in[3], float out[3]) {
    float len = std::sqrt(in[0] * in[0] + in[1] * in[1] + in[2] * in[2]);
    if (len < 1e-6f) {
        out[0] = 0.0f; out[1] = -1.0f; out[2] = 0.0f;
        return;
    }
    for (int k = 0; k < 3; ++k) {
        out[k] = in[k] / len;
    }
}

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Не удалось открыть файл шейдера: " + filename);
    }
    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();
    return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& code, VkDevice device) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule;
    if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        throw std::runtime_error("Не удалось создать модуль шейдера!");
    }
    return shaderModule;
}

Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool hostVisible = true) {
    auto& ctx = graphics::internal::context;

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocCreateInfo{};
    allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    if (hostVisible) {
        allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } else {
        allocCreateInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }

    Buffer result;
    VmaAllocationInfo allocInfo{};
    vmaCreateBuffer(ctx.allocator, &bufferInfo, &allocCreateInfo,
                    &result.buffer, &result.allocation, &allocInfo);
    result.mapped = allocInfo.pMappedData;
    return result;
}

void uploadBuffer(const Buffer& buffer, const void* data, size_t size, size_t offset = 0) {
    auto& ctx = graphics::internal::context;
    std::memcpy(static_cast<char*>(buffer.mapped) + offset, data, size);
    vmaFlushAllocation(ctx.allocator, buffer.allocation, offset, size);
}

void destroyBuffer(Buffer& buffer) {
    auto& ctx = graphics::internal::context;
    vmaDestroyBuffer(ctx.allocator, buffer.buffer, buffer.allocation);
    buffer = {};
}

VkCommandBuffer beginOneTimeCommands() {
    auto& ctx = graphics::internal::context;

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = uploadCommandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(ctx.device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);
    return cmd;
}

void endOneTimeCommands(VkCommandBuffer cmd) {
    auto& ctx = graphics::internal::context;

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.graphics_queue);

    vkFreeCommandBuffers(ctx.device, uploadCommandPool, 1, &cmd);
}

Buffer createDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer staging = createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    uploadBuffer(staging, data, size);

    Buffer result = createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);

    VkCommandBuffer cmd = beginOneTimeCommands();
    VkBufferCopy region{};
    region.size = size;
    vkCmdCopyBuffer(cmd, staging.buffer, result.buffer, 1, &region);
    endOneTimeCommands(cmd);

    destroyBuffer(staging);
    return result;
}

void transitionImageLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    VkPipelineStageFlags srcStage;
    VkPipelineStageFlags dstStage;
    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }

    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

Texture loadTexture(const std::string& path) {
    auto& ctx = graphics::internal::context;

    int width = 0, height = 0, channels = 0;
    stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
    if (!pixels) {
        throw std::runtime_error("Не удалось загрузить текстуру: " + path);
    }

    VkDeviceSize imageSize = (VkDeviceSize)width * height * 4;
    Buffer staging = createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    uploadBuffer(staging, pixels, imageSize);
    stbi_image_free(pixels);

    Texture texture;

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    imageInfo.extent = { (uint32_t)width, (uint32_t)height, 1 };
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocCreateInfo{};
    allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    vmaCreateImage(ctx.allocator, &imageInfo, &allocCreateInfo, &texture.image, &texture.allocation, nullptr);

    VkCommandBuffer cmd = beginOneTimeCommands();
    transitionImageLayout(cmd, texture.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    VkBufferImageCopy region{};
    region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.imageExtent = { (uint32_t)width, (uint32_t)height, 1 };
    vkCmdCopyBufferToImage(cmd, staging.buffer, texture.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    transitionImageLayout(cmd, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    endOneTimeCommands(cmd);

    destroyBuffer(staging);

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vkCreateImageView(ctx.device, &viewInfo, nullptr, &texture.view);

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.maxLod = 0.0f;
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    vkCreateSampler(ctx.device, &samplerInfo, nullptr, &texture.sampler);

    return texture;
}

void destroyTexture(Texture& texture) {
    auto& ctx = graphics::internal::context;
    vkDestroySampler(ctx.device, texture.sampler, nullptr);
    vkDestroyImageView(ctx.device, texture.view, nullptr);
    vmaDestroyImage(ctx.allocator, texture.image, texture.allocation);
    texture = {};
}

VkDescriptorSetLayoutBinding makeLayoutBinding(uint32_t binding, VkDescriptorType type, VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding result{};
    result.binding = binding;
    result.descriptorType = type;
    result.descriptorCount = 1;
    result.stageFlags = stages;
    return result;
}

VkWriteDescriptorSet makeBufferWrite(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                                     const VkDescriptorBufferInfo* info) {
    VkWriteDescriptorSet result{};
    result.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    result.dstSet = set;
    result.dstBinding = binding;
    result.descriptorCount = 1;
    result.descriptorType = type;
    result.pBufferInfo = info;
    return result;
}

void createShadowMap() {
    auto& ctx = graphics::internal::context;

    const VkFormat candidates[] = { VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM };
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    shadowFormat = VK_FORMAT_UNDEFINED;
    for (VkFormat format : candidates) {
        VkFormatProperties properties;
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, format, &properties);
        if ((properties.optimalTilingFeatures & required) == required) {
            shadowFormat = format;
            break;
        }
    }
    if (shadowFormat == VK_FORMAT_UNDEFINED) {
        throw std::runtime_error("Не найден формат глубины для карты теней");
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = shadowFormat;
    imageInfo.extent = { kShadowMapSize, kShadowMapSize, 1 };
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocCreateInfo{};
    allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocCreateInfo.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    vmaCreateImage(ctx.allocator, &imageInfo, &allocCreateInfo, &shadowImage, &shadowAllocation, nullptr);

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = shadowImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = shadowFormat;
    viewInfo.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    vkCreateImageView(ctx.device, &viewInfo, nullptr, &shadowView);

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    vkCreateSampler(ctx.device, &samplerInfo, nullptr, &shadowSampler);
}

void transitionShadowMap(VkCommandBuffer cmd, VkImageLayout oldLayout, VkImageLayout newLayout,
                         VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                         VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = shadowImage;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool initialize() {
    auto& ctx = graphics::internal::context;

    VkCommandPoolCreateInfo uploadPoolInfo{};
    uploadPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    uploadPoolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    uploadPoolInfo.queueFamilyIndex = ctx.graphics_queue_index;
    vkCreateCommandPool(ctx.device, &uploadPoolInfo, nullptr, &uploadCommandPool);

    std::vector<Vertex> vertices;
    std::vector<uint16_t> indices;
    cubeMesh = addProceduralCube(vertices, indices);
    floorMesh = addProceduralPlane(vertices, indices, 5.0f);
    wallMesh = addProceduralPlane(vertices, indices, 1.0f);

    auto vertCode = readFile("shaders/cube.vert.spv");
    auto fragCode = readFile("shaders/cube.frag.spv");
    vertShaderModule = createShaderModule(vertCode, ctx.device);
    fragShaderModule = createShaderModule(fragCode, ctx.device);
    auto shadowVertCode = readFile("shaders/shadowmapping.vert.spv");
    shadowVertShaderModule = createShaderModule(shadowVertCode, ctx.device);

    vertexBuffer = createDeviceBuffer(vertices.data(), sizeof(Vertex) * vertices.size(),
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    indexBuffer = createDeviceBuffer(indices.data(), sizeof(uint16_t) * indices.size(),
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

    for (uint32_t i = 0; i < kTextureCount; ++i) {
        textures[i] = loadTexture(kTexturePaths[i]);
    }

    createShadowMap();

    VkPhysicalDeviceProperties deviceProperties;
    vkGetPhysicalDeviceProperties(ctx.physical_device, &deviceProperties);
    VkDeviceSize alignment = deviceProperties.limits.minUniformBufferOffsetAlignment;
    modelStride = (sizeof(ModelUniform) + alignment - 1) & ~(alignment - 1);

    sceneBuffer = createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    modelBuffer = createBuffer(modelStride * kObjectCount, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    pointLightBuffer = createBuffer(sizeof(PointLightGpu) * kMaxPointLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    spotLightBuffer = createBuffer(sizeof(SpotLightGpu) * kMaxSpotLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    shadowBuffer = createBuffer(sizeof(math::Mat4), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

    // Набор дескрипторов 0: данные сцены
    VkDescriptorSetLayoutBinding sceneBindings[4] = {
        makeLayoutBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
        makeLayoutBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT),
        makeLayoutBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT),
        makeLayoutBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
    };
    VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{};
    sceneLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sceneLayoutInfo.bindingCount = 4;
    sceneLayoutInfo.pBindings = sceneBindings;
    vkCreateDescriptorSetLayout(ctx.device, &sceneLayoutInfo, nullptr, &sceneSetLayout);

    // Набор дескрипторов 1: динамический uniform буфер моделей и текстура
    VkDescriptorSetLayoutBinding modelBindings[2] = {
        makeLayoutBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT),
        makeLayoutBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)
    };
    VkDescriptorSetLayoutCreateInfo modelLayoutInfo{};
    modelLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    modelLayoutInfo.bindingCount = 2;
    modelLayoutInfo.pBindings = modelBindings;
    vkCreateDescriptorSetLayout(ctx.device, &modelLayoutInfo, nullptr, &modelSetLayout);

    VkDescriptorSetLayout setLayouts[2] = { sceneSetLayout, modelSetLayout };

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(PushConsts);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 2;
    pipelineLayoutInfo.pSetLayouts = setLayouts;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    vkCreatePipelineLayout(ctx.device, &pipelineLayoutInfo, nullptr, &pipelineLayout);

    VkPipelineShaderStageCreateInfo vertStageInfo{};
    vertStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertStageInfo.module = vertShaderModule;
    vertStageInfo.pName = "main";

    VkPipelineShaderStageCreateInfo fragStageInfo{};
    fragStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragStageInfo.module = fragShaderModule;
    fragStageInfo.pName = "main";

    VkPipelineShaderStageCreateInfo shaderStages[] = { vertStageInfo, fragStageInfo };

    VkVertexInputBindingDescription bindingDesc{};
    bindingDesc.binding = 0;
    bindingDesc.stride = sizeof(Vertex);
    bindingDesc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attrDesc[3]{};
    attrDesc[0].binding = 0; attrDesc[0].location = 0;
    attrDesc[0].format = VK_FORMAT_R32G32B32_SFLOAT; attrDesc[0].offset = offsetof(Vertex, pos);
    attrDesc[1].binding = 0; attrDesc[1].location = 1;
    attrDesc[1].format = VK_FORMAT_R32G32B32_SFLOAT; attrDesc[1].offset = offsetof(Vertex, normal);
    attrDesc[2].binding = 0; attrDesc[2].location = 2;
    attrDesc[2].format = VK_FORMAT_R32G32_SFLOAT; attrDesc[2].offset = offsetof(Vertex, uv);

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInputInfo.vertexBindingDescriptionCount = 1;
    vertexInputInfo.pVertexBindingDescriptions = &bindingDesc;
    vertexInputInfo.vertexAttributeDescriptionCount = 3;
    vertexInputInfo.pVertexAttributeDescriptions = attrDesc;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.lineWidth = 1.0f;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInputInfo;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = ctx.render_pass;
    pipelineInfo.subpass = 0;

    if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &graphicsPipeline) != VK_SUCCESS) {
        std::cerr << "[ERROR] Failed to create graphics pipeline!\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo shadowStageInfo{};
    shadowStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shadowStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
    shadowStageInfo.module = shadowVertShaderModule;
    shadowStageInfo.pName = "main";

    VkPipelineVertexInputStateCreateInfo shadowVertexInput = vertexInputInfo;
    shadowVertexInput.vertexAttributeDescriptionCount = 1;

    VkPipelineRasterizationStateCreateInfo shadowRasterizer = rasterizer;
    shadowRasterizer.depthBiasEnable = VK_TRUE;

    VkPipelineColorBlendStateCreateInfo shadowBlending{};
    shadowBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;

    VkDynamicState shadowDynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS
    };
    VkPipelineDynamicStateCreateInfo shadowDynamicState{};
    shadowDynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    shadowDynamicState.dynamicStateCount = 3;
    shadowDynamicState.pDynamicStates = shadowDynamicStates;

    VkPipelineRenderingCreateInfo shadowRenderingInfo{};
    shadowRenderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    shadowRenderingInfo.depthAttachmentFormat = shadowFormat;

    VkGraphicsPipelineCreateInfo shadowPipelineInfo = pipelineInfo;
    shadowPipelineInfo.pNext = &shadowRenderingInfo;
    shadowPipelineInfo.stageCount = 1;
    shadowPipelineInfo.pStages = &shadowStageInfo;
    shadowPipelineInfo.pVertexInputState = &shadowVertexInput;
    shadowPipelineInfo.pRasterizationState = &shadowRasterizer;
    shadowPipelineInfo.pColorBlendState = &shadowBlending;
    shadowPipelineInfo.pDynamicState = &shadowDynamicState;
    shadowPipelineInfo.renderPass = VK_NULL_HANDLE;

    if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &shadowPipelineInfo, nullptr, &shadowPipeline) != VK_SUCCESS) {
        std::cerr << "[ERROR] Failed to create shadow pipeline!\n";
        return false;
    }

    VkDescriptorPoolSize poolSizes[4]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = 2;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    poolSizes[1].descriptorCount = kTextureCount;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[2].descriptorCount = 2;
    poolSizes[3].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[3].descriptorCount = kTextureCount + 1;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = 4;
    poolInfo.pPoolSizes = poolSizes;
    poolInfo.maxSets = 2 + kTextureCount;
    vkCreateDescriptorPool(ctx.device, &poolInfo, nullptr, &descriptorPool);

    VkDescriptorSetLayout allocLayouts[2 + kTextureCount];
    allocLayouts[0] = sceneSetLayout;
    allocLayouts[1] = sceneSetLayout;
    for (uint32_t i = 0; i < kTextureCount; ++i) {
        allocLayouts[2 + i] = modelSetLayout;
    }

    VkDescriptorSet sets[2 + kTextureCount];
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = 2 + kTextureCount;
    allocInfo.pSetLayouts = allocLayouts;
    vkAllocateDescriptorSets(ctx.device, &allocInfo, sets);
    sceneDescriptorSet = sets[0];
    shadowSceneDescriptorSet = sets[1];
    for (uint32_t i = 0; i < kTextureCount; ++i) {
        modelDescriptorSets[i] = sets[2 + i];
    }

    VkDescriptorBufferInfo sceneInfo{ sceneBuffer.buffer, 0, sizeof(SceneUniforms) };
    VkDescriptorBufferInfo pointInfo{ pointLightBuffer.buffer, 0, sizeof(PointLightGpu) * kMaxPointLights };
    VkDescriptorBufferInfo spotInfo{ spotLightBuffer.buffer, 0, sizeof(SpotLightGpu) * kMaxSpotLights };
    VkDescriptorBufferInfo shadowUniformInfo{ shadowBuffer.buffer, 0, sizeof(math::Mat4) };
    VkDescriptorBufferInfo modelInfo{ modelBuffer.buffer, 0, sizeof(ModelUniform) };
    VkDescriptorImageInfo shadowImageInfo{ shadowSampler, shadowView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo imageInfos[kTextureCount];

    VkWriteDescriptorSet shadowImageWrite{};
    shadowImageWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    shadowImageWrite.dstSet = sceneDescriptorSet;
    shadowImageWrite.dstBinding = 3;
    shadowImageWrite.descriptorCount = 1;
    shadowImageWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    shadowImageWrite.pImageInfo = &shadowImageInfo;

    std::vector<VkWriteDescriptorSet> writes = {
        makeBufferWrite(sceneDescriptorSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &sceneInfo),
        makeBufferWrite(sceneDescriptorSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &pointInfo),
        makeBufferWrite(sceneDescriptorSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &spotInfo),
        shadowImageWrite,
        makeBufferWrite(shadowSceneDescriptorSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &shadowUniformInfo)
    };
    for (uint32_t i = 0; i < kTextureCount; ++i) {
        imageInfos[i] = { textures[i].sampler, textures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        writes.push_back(makeBufferWrite(modelDescriptorSets[i], 0,
                                         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, &modelInfo));

        VkWriteDescriptorSet imageWrite{};
        imageWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        imageWrite.dstSet = modelDescriptorSets[i];
        imageWrite.dstBinding = 1;
        imageWrite.descriptorCount = 1;
        imageWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        imageWrite.pImageInfo = &imageInfos[i];
        writes.push_back(imageWrite);
    }
    vkUpdateDescriptorSets(ctx.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);

    return true;
}

void shutdown() {
    auto& ctx = graphics::internal::context;
    vkQueueWaitIdle(ctx.graphics_queue);

    vkDestroyPipeline(ctx.device, shadowPipeline, nullptr);
    vkDestroyPipeline(ctx.device, graphicsPipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipelineLayout, nullptr);
    vkDestroyShaderModule(ctx.device, shadowVertShaderModule, nullptr);
    vkDestroyShaderModule(ctx.device, fragShaderModule, nullptr);
    vkDestroyShaderModule(ctx.device, vertShaderModule, nullptr);

    for (uint32_t i = 0; i < kTextureCount; ++i) {
        destroyTexture(textures[i]);
    }

    vkDestroySampler(ctx.device, shadowSampler, nullptr);
    vkDestroyImageView(ctx.device, shadowView, nullptr);
    vmaDestroyImage(ctx.allocator, shadowImage, shadowAllocation);

    destroyBuffer(shadowBuffer);
    destroyBuffer(spotLightBuffer);
    destroyBuffer(pointLightBuffer);
    destroyBuffer(modelBuffer);
    destroyBuffer(sceneBuffer);
    destroyBuffer(indexBuffer);
    destroyBuffer(vertexBuffer);

    vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, modelSetLayout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, sceneSetLayout, nullptr);
    vkDestroyCommandPool(ctx.device, uploadCommandPool, nullptr);
}

void update([[maybe_unused]] double time) {
    // ИНТЕРФЕЙС 1.1
    ImGui::Begin("Projection Settings");
    ImGui::Text("Choose Projection Type:");
    ImGui::RadioButton("Perspective", &projectionMode, 1);
    ImGui::RadioButton("Orthographic", &projectionMode, 0);
    ImGui::End();

    // ИНТЕРФЕЙС 1.2
    ImGui::Begin("Transform Settings");
    ImGui::SliderFloat3("Position", cubePosition, -5.0f, 5.0f);
    ImGui::SliderFloat3("Rotation", cubeRotation, -3.14159f, 3.14159f);
    ImGui::SliderFloat3("Scale", cubeScale, 0.1f, 3.0f);
    ImGui::End();

    // ИНТЕРФЕЙС 1.3
    ImGui::Begin("Animation Settings");
    ImGui::Checkbox("Pause Animation", &is_animation_paused);
    ImGui::SliderFloat("Speed", &animation_speed, 0.0f, 3.0f);
    ImGui::SliderFloat("Radius", &trajectory_radius, 0.5f, 2.0f);

    const char* traj_types[] = { "Circle", "Figure-8" };
    ImGui::Combo("Trajectory Type", &trajectory_type, traj_types, IM_ARRAYSIZE(traj_types));
    ImGui::End();

    // ИНТЕРФЕЙС 2.1
    ImGui::Begin("Camera Settings");
    ImGui::DragFloat3("Position", cameraPosition, 0.05f);
    ImGui::SliderFloat("Pitch", &cameraRotation[0], -89.0f, 89.0f);
    ImGui::SliderFloat("Yaw", &cameraRotation[1], -180.0f, 180.0f);
    ImGui::SliderFloat("Roll", &cameraRotation[2], -180.0f, 180.0f);
    ImGui::SliderFloat("Field of View", &cameraFov, 10.0f, 120.0f);
    ImGui::End();

    // ИНТЕРФЕЙС 2.2
    ImGui::Begin("Scene Lighting");
    ImGui::Text("Ambient light");
    ImGui::ColorEdit3("Ambient Color", ambientColor);
    ImGui::SliderFloat("Ambient Intensity", &ambientIntensity, 0.0f, 1.0f);
    ImGui::Separator();
    ImGui::Text("Directional light");
    ImGui::DragFloat3("Direction", directionalDirection, 0.01f, -1.0f, 1.0f);
    ImGui::ColorEdit3("Color", directionalColor);
    ImGui::SliderFloat("Intensity", &directionalIntensity, 0.0f, 5.0f);
    ImGui::End();

    // ИНТЕРФЕЙС 2.3
    ImGui::Begin("Material Settings");
    ImGui::ColorEdit3("Specular Color", materialSpecular);
    ImGui::SliderFloat("Shininess", &materialShininess, 1.0f, 512.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::End();

    // ИНТЕРФЕЙС 2.4
    ImGui::Begin("Point Lights");
    ImGui::BeginDisabled(pointLights.size() >= kMaxPointLights);
    if (ImGui::Button("Add point light")) {
        pointLights.push_back(PointLightState{});
    }
    ImGui::EndDisabled();
    int removePoint = -1;
    for (int i = 0; i < (int)pointLights.size(); ++i) {
        PointLightState& light = pointLights[i];
        ImGui::PushID(i);
        std::string title = "Point light " + std::to_string(i);
        if (ImGui::CollapsingHeader(title.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::DragFloat3("Position", light.position, 0.05f);
            ImGui::ColorEdit3("Color", light.color);
            ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 100.0f);
            if (ImGui::Button("Remove")) {
                removePoint = i;
            }
        }
        ImGui::PopID();
    }
    if (removePoint >= 0) {
        pointLights.erase(pointLights.begin() + removePoint);
    }
    ImGui::End();

    // ИНТЕРФЕЙС 2.5
    ImGui::Begin("Spot Lights");
    ImGui::BeginDisabled(spotLights.size() >= kMaxSpotLights);
    if (ImGui::Button("Add spot light")) {
        spotLights.push_back(SpotLightState{});
    }
    ImGui::EndDisabled();
    int removeSpot = -1;
    for (int i = 0; i < (int)spotLights.size(); ++i) {
        SpotLightState& light = spotLights[i];
        ImGui::PushID(i);
        std::string title = "Spot light " + std::to_string(i);
        if (ImGui::CollapsingHeader(title.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::DragFloat3("Position", light.position, 0.05f);
            ImGui::DragFloat3("Direction", light.direction, 0.01f, -1.0f, 1.0f);
            ImGui::ColorEdit3("Color", light.color);
            ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 200.0f);
            ImGui::SliderFloat("Outer Angle", &light.outerAngle, 1.0f, 89.0f);
            light.innerAngle = std::min(light.innerAngle, light.outerAngle);
            ImGui::SliderFloat("Inner Angle", &light.innerAngle, 0.0f, light.outerAngle);
            if (ImGui::Button("Remove")) {
                removeSpot = i;
            }
        }
        ImGui::PopID();
    }
    if (removeSpot >= 0) {
        spotLights.erase(spotLights.begin() + removeSpot);
    }
    ImGui::End();

    // ИНТЕРФЕЙС 3.1
    ImGui::Begin("Scene Objects");
    ImGui::Checkbox("Show Floor", &showFloor);
    ImGui::Checkbox("Show Walls", &showWalls);
    ImGui::Checkbox("Wall Sampling Effect", &wallEffect);
    ImGui::Separator();
    ImGui::Combo("Cube Texture", &cubeTextureIndex, kTextureNames, (int)kTextureCount);
    ImGui::Combo("Floor Texture", &floorTextureIndex, kTextureNames, (int)kTextureCount);
    ImGui::Combo("Walls Texture", &wallTextureIndex, kTextureNames, (int)kTextureCount);
    ImGui::End();

    // ИНТЕРФЕЙС 4.1
    ImGui::Begin("Shadow Settings");
    ImGui::SliderFloat("Shadow Area", &shadowArea, 2.0f, 30.0f);
    ImGui::SliderFloat("Depth Bias Constant", &shadowBiasConstant, 0.0f, 10.0f);
    ImGui::SliderFloat("Depth Bias Slope", &shadowBiasSlope, 0.0f, 10.0f);
    ImGui::End();

    auto& ctx = graphics::internal::context;

    effectTime += (float)ImGui::GetIO().DeltaTime;

    if (!is_animation_paused) {
        anim_accumulated_time += (float)ImGui::GetIO().DeltaTime * animation_speed;
    }
    float t = anim_accumulated_time;

    float anim_x = 0.0f, anim_z = 0.0f;
    if (trajectory_type == 0) {
        anim_x = trajectory_radius * std::cos(t);
        anim_z = trajectory_radius * std::sin(t);
    } else {
        anim_x = trajectory_radius * std::sin(t);
        anim_z = trajectory_radius * std::sin(t) * std::cos(t);
    }

    math::Mat4 scaleMat = math::mat4Scale(cubeScale[0], cubeScale[1], cubeScale[2]);
    math::Mat4 rotX = math::mat4RotateX(cubeRotation[0]);
    math::Mat4 rotY = math::mat4RotateY(cubeRotation[1]);
    math::Mat4 rotZ = math::mat4RotateZ(cubeRotation[2]);
    math::Mat4 rotationMat = math::mat4Multiply(rotZ, math::mat4Multiply(rotY, rotX));
    math::Mat4 manualTranslate = math::mat4Translate(cubePosition[0], cubePosition[1], cubePosition[2]);
    math::Mat4 animTranslate = math::mat4Translate(anim_x, 0.0f, anim_z);

    math::Mat4 cubeModel = math::mat4Multiply(rotationMat, scaleMat);
    cubeModel = math::mat4Multiply(animTranslate, cubeModel);
    cubeModel = math::mat4Multiply(manualTranslate, cubeModel);

    math::Mat4 floorModel = math::mat4Multiply(math::mat4Translate(0.0f, -1.0f, 0.0f),
                                               math::mat4Scale(10.0f, 1.0f, 10.0f));

    math::Mat4 view = math::mat4View(cameraPosition,
                                     math::radians(cameraRotation[0]),
                                     math::radians(cameraRotation[1]),
                                     math::radians(cameraRotation[2]));

    float aspect = (float)ctx.swapchain_extent.width / (float)ctx.swapchain_extent.height;
    math::Mat4 proj;
    if (projectionMode == 1) {
        proj = math::mat4Perspective(math::radians(cameraFov), aspect, 0.1f, 100.0f);
    } else {
        float size = 2.0f;
        proj = math::mat4Orthographic(-size * aspect, size * aspect, -size, size, 0.1f, 100.0f);
    }
    for (int j = 0; j < 4; ++j) {
        proj[1][j] *= -1.0f;
    }

    float sunDirection[3];
    normalizeDirection(directionalDirection, sunDirection);
    const float sunTarget[3] = { 0.0f, 0.0f, 0.0f };
    const float sunUp[3] = { 0.0f, 1.0f, 0.0f };
    const float sunPosition[3] = {
        sunTarget[0] - sunDirection[0] * kSunDistance,
        sunTarget[1] - sunDirection[1] * kSunDistance,
        sunTarget[2] - sunDirection[2] * kSunDistance
    };
    math::Mat4 sunView = math::mat4LookAt(sunPosition, sunTarget, sunUp);
    math::Mat4 sunProj = math::mat4Orthographic(-shadowArea, shadowArea, -shadowArea, shadowArea,
                                                0.1f, kSunDistance * 2.0f);
    math::Mat4 shadowProjection = math::mat4Multiply(sunProj, sunView);
    uploadBuffer(shadowBuffer, &shadowProjection, sizeof(shadowProjection));

    SceneUniforms scene{};
    scene.viewProjection = math::mat4Multiply(proj, view);
    scene.shadowProjection = shadowProjection;
    std::memcpy(scene.cameraPosition, cameraPosition, sizeof(cameraPosition));
    normalizeDirection(directionalDirection, scene.directionalLightDirection);
    for (int k = 0; k < 3; ++k) {
        scene.directionalLightColor[k] = directionalColor[k] * directionalIntensity;
        scene.ambientLight[k] = ambientColor[k] * ambientIntensity;
    }
    scene.pointLightCount = (uint32_t)pointLights.size();
    scene.spotLightCount = (uint32_t)spotLights.size();
    uploadBuffer(sceneBuffer, &scene, sizeof(scene));

    ModelUniform cubeUniform{};
    cubeUniform.model = cubeModel;
    std::memcpy(cubeUniform.specular, materialSpecular, sizeof(materialSpecular));
    cubeUniform.alpha = materialShininess;
    uploadBuffer(modelBuffer, &cubeUniform, sizeof(cubeUniform), kCubeObject * modelStride);

    ModelUniform floorUniform{};
    floorUniform.model = floorModel;
    floorUniform.specular[0] = floorUniform.specular[1] = floorUniform.specular[2] = 0.1f;
    floorUniform.alpha = 16.0f;
    uploadBuffer(modelBuffer, &floorUniform, sizeof(floorUniform), kFloorObject * modelStride);

    auto uploadWall = [&](uint32_t objectIndex, const math::Mat4& wallModel) {
        ModelUniform wallUniform{};
        wallUniform.model = wallModel;
        wallUniform.specular[0] = wallUniform.specular[1] = wallUniform.specular[2] = 0.2f;
        wallUniform.alpha = 16.0f;
        uploadBuffer(modelBuffer, &wallUniform, sizeof(wallUniform), objectIndex * modelStride);
    };
    uploadWall(kBackWallObject,
               math::mat4Multiply(math::mat4Translate(0.0f, 2.0f, -5.0f),
               math::mat4Multiply(math::mat4RotateX(math::kPi / 2.0f), math::mat4Scale(10.0f, 1.0f, 6.0f))));
    uploadWall(kLeftWallObject,
               math::mat4Multiply(math::mat4Translate(-5.0f, 2.0f, 0.0f),
               math::mat4Multiply(math::mat4RotateZ(-math::kPi / 2.0f), math::mat4Scale(6.0f, 1.0f, 10.0f))));
    uploadWall(kRightWallObject,
               math::mat4Multiply(math::mat4Translate(5.0f, 2.0f, 0.0f),
               math::mat4Multiply(math::mat4RotateZ(math::kPi / 2.0f), math::mat4Scale(6.0f, 1.0f, 10.0f))));

    if (!pointLights.empty()) {
        std::vector<PointLightGpu> gpu(pointLights.size());
        for (size_t i = 0; i < pointLights.size(); ++i) {
            const PointLightState& src = pointLights[i];
            std::memcpy(gpu[i].position, src.position, sizeof(src.position));
            for (int k = 0; k < 3; ++k) {
                gpu[i].color[k] = src.color[k] * src.intensity;
            }
        }
        uploadBuffer(pointLightBuffer, gpu.data(), gpu.size() * sizeof(PointLightGpu));
    }

    if (!spotLights.empty()) {
        std::vector<SpotLightGpu> gpu(spotLights.size());
        for (size_t i = 0; i < spotLights.size(); ++i) {
            const SpotLightState& src = spotLights[i];
            std::memcpy(gpu[i].position, src.position, sizeof(src.position));
            normalizeDirection(src.direction, gpu[i].direction);
            for (int k = 0; k < 3; ++k) {
                gpu[i].color[k] = src.color[k] * src.intensity;
            }
            gpu[i].innerCos = std::cos(math::radians(src.innerAngle));
            gpu[i].outerCos = std::cos(math::radians(src.outerAngle));
        }
        uploadBuffer(spotLightBuffer, gpu.data(), gpu.size() * sizeof(SpotLightGpu));
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx = graphics::internal::context;

    struct DrawItem {
        uint32_t object;
        const MeshRange* mesh;
        uint32_t texture;
        uint32_t effect;
    };
    std::vector<DrawItem> items;
    items.push_back({ kCubeObject, &cubeMesh, (uint32_t)cubeTextureIndex, 0 });
    if (showFloor) {
        items.push_back({ kFloorObject, &floorMesh, (uint32_t)floorTextureIndex, 0 });
    }
    if (showWalls) {
        uint32_t effect = wallEffect ? 1 : 0;
        items.push_back({ kBackWallObject, &wallMesh, (uint32_t)wallTextureIndex, effect });
        items.push_back({ kLeftWallObject, &wallMesh, (uint32_t)wallTextureIndex, effect });
        items.push_back({ kRightWallObject, &wallMesh, (uint32_t)wallTextureIndex, effect });
    }

    vkResetCommandBuffer(fd.command_buffer, 0);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(fd.command_buffer, &beginInfo);

    VkBuffer vertexBuffers[] = { vertexBuffer.buffer };
    VkDeviceSize offsets[] = { 0 };

    const VkPipelineStageFlags depthTestStages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

    transitionShadowMap(fd.command_buffer,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        0, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        depthTestStages, depthTestStages);

    VkRenderingAttachmentInfo shadowDepthAttachment{};
    shadowDepthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    shadowDepthAttachment.imageView = shadowView;
    shadowDepthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowDepthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    shadowDepthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    shadowDepthAttachment.clearValue.depthStencil = { 1.0f, 0 };

    VkRenderingInfo shadowRenderingInfo{};
    shadowRenderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    shadowRenderingInfo.renderArea = { { 0, 0 }, { kShadowMapSize, kShadowMapSize } };
    shadowRenderingInfo.layerCount = 1;
    shadowRenderingInfo.pDepthAttachment = &shadowDepthAttachment;

    vkCmdBeginRendering(fd.command_buffer, &shadowRenderingInfo);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);

    VkViewport shadowViewport{};
    shadowViewport.width = (float)kShadowMapSize;
    shadowViewport.height = (float)kShadowMapSize;
    shadowViewport.minDepth = 0.0f;
    shadowViewport.maxDepth = 1.0f;
    vkCmdSetViewport(fd.command_buffer, 0, 1, &shadowViewport);

    VkRect2D shadowScissor{};
    shadowScissor.extent = { kShadowMapSize, kShadowMapSize };
    vkCmdSetScissor(fd.command_buffer, 0, 1, &shadowScissor);

    vkCmdSetDepthBias(fd.command_buffer, shadowBiasConstant, 0.0f, shadowBiasSlope);

    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);

    for (const DrawItem& item : items) {
        VkDescriptorSet shadowSets[2] = { shadowSceneDescriptorSet, modelDescriptorSets[0] };
        uint32_t dynamicOffset = static_cast<uint32_t>(item.object * modelStride);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                0, 2, shadowSets, 1, &dynamicOffset);
        vkCmdDrawIndexed(fd.command_buffer, item.mesh->indexCount, 1,
                         item.mesh->firstIndex, item.mesh->vertexOffset, 0);
    }

    vkCmdEndRendering(fd.command_buffer);

    transitionShadowMap(fd.command_buffer,
                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                        depthTestStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

    VkRenderPassBeginInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassInfo.renderPass = ctx.render_pass;
    renderPassInfo.framebuffer = fd.framebuffer;
    renderPassInfo.renderArea.offset = { 0, 0 };
    renderPassInfo.renderArea.extent = ctx.swapchain_extent;

    VkClearValue clearValues[2];
    clearValues[0].color = {{ 0.1f, 0.1f, 0.1f, 1.0f }};
    clearValues[1].depthStencil = { 1.0f, 0 };
    renderPassInfo.clearValueCount = 2;
    renderPassInfo.pClearValues = clearValues;

    vkCmdBeginRenderPass(fd.command_buffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

    VkViewport viewport{};
    viewport.width = (float)ctx.swapchain_extent.width;
    viewport.height = (float)ctx.swapchain_extent.height;
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.extent = ctx.swapchain_extent;
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);

    for (const DrawItem& item : items) {
        VkDescriptorSet descriptorSets[2] = { sceneDescriptorSet, modelDescriptorSets[item.texture] };
        uint32_t dynamicOffset = static_cast<uint32_t>(item.object * modelStride);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                0, 2, descriptorSets, 1, &dynamicOffset);

        PushConsts consts{ item.effect, effectTime };
        vkCmdPushConstants(fd.command_buffer, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(consts), &consts);

        vkCmdDrawIndexed(fd.command_buffer, item.mesh->indexCount, 1,
                         item.mesh->firstIndex, item.mesh->vertexOffset, 0);
    }

    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
