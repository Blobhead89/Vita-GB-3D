#include <vitaGL.h>
#include <psp2/audioout.h>
#include <psp2/ctrl.h>
#include <psp2/io/dirent.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>
#include <psp2/kernel/clib.h>
#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>
#include <psp2/motion.h>
#include <psp2/power.h>

#include <imgui_vita.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

uint8_t audio_read(uint_fast32_t address);
void audio_write(uint_fast32_t address, uint8_t value);

#define ENABLE_SOUND 1
#define ENABLE_LCD 1
#include "peanut_gb.h"

unsigned int _newlib_heap_size_user = 64 * 1024 * 1024;

namespace
{

const char *const ROM_DIRECTORY = "ux0:/data/peanutgb/roms";
const char *const ROM_DIRECTORIES[] =
{
	"ux0:/data/peanutgb/roms",
	"ux0:/data/vita_gb/roms",
	"ux0:/roms/gb"
};
const char *const SAVE_DIRECTORY = "ux0:/data/peanutgb/saves";
const char *const STATE_DIRECTORY = "ux0:/data/peanutgb/states";
const size_t MAX_ROM_SIZE = 8 * 1024 * 1024;
constexpr int PALETTE_COUNT = 10;
constexpr size_t SAVE_SLOT_COUNT = 3;
constexpr size_t REWIND_CAPACITY = 40;
constexpr uint32_t SAVE_STATE_VERSION = 1;
constexpr int AUDIO_SAMPLE_RATE = 44100;
constexpr int AUDIO_BLOCK_SAMPLES = 512;
constexpr size_t AUDIO_RING_SAMPLES = 8192;
constexpr uint32_t GB_FRAME_CYCLES = 70224;
constexpr uint32_t GB_CLOCK_HZ = 4194304;

// 256x256 power-of-two RGBA buffer (top-left 160x144 holds the Game Boy LCD).
uint32_t tex_buf[256][256];
uint8_t lcd_pixels[LCD_WIDTH * LCD_HEIGHT];
constexpr size_t MAX_VOXEL_VERTICES = 700000;
constexpr size_t MAX_VOXEL_BATCH_VERTICES = 0xC000;
constexpr int VOXEL_TILE_SIZE = 8;
constexpr int VOXEL_TILE_COLUMNS = LCD_WIDTH / VOXEL_TILE_SIZE;
constexpr int VOXEL_TILE_ROWS = LCD_HEIGHT / VOXEL_TILE_SIZE;
constexpr size_t VOXEL_TILE_COUNT =
		VOXEL_TILE_COLUMNS * VOXEL_TILE_ROWS;
float voxel_vertices[MAX_VOXEL_VERTICES * 3];
uint8_t voxel_colors[MAX_VOXEL_VERTICES * 4];
float voxel_z0[LCD_HEIGHT][LCD_WIDTH];
float voxel_z1[LCD_HEIGHT][LCD_WIDTH];
uint8_t voxel_solid[LCD_HEIGHT][LCD_WIDTH];
uint8_t voxel_base_colors[LCD_HEIGHT][LCD_WIDTH][4];
size_t voxel_vertex_count = 0;
GLuint dynamic_voxel_vbos[3] = {0, 0, 0};
GLuint static_shell_vbo = 0;
GLsizei static_shell_vertex_count = 0;
GLsizei static_rim_vertex_count = 0;
uint64_t frame_counter = 0;
double mesh_time_ms = 0.0;
double render_submit_ms = 0.0;
bool profiler_hud_enabled = false;
int backdrop_mode = 0;
float cam_zoom = 0.0f;
bool gyro_parallax_enabled = false;
bool motion_sampling = false;
float gyro_yaw_baseline = 0.0f;
float gyro_pitch_baseline = 0.0f;
float gyro_yaw_offset = 0.0f;
float gyro_pitch_offset = 0.0f;
float audio_volume = 100.0f;
bool audio_muted = false;
int selected_state_slot = 0;
bool rewind_active = false;
unsigned int rewind_capture_counter = 0;
unsigned int rewind_playback_counter = 0;

struct RewindSnapshot
{
	struct gb_s state;
	std::vector<uint8_t> cart_ram;
	uint8_t lcd[LCD_WIDTH * LCD_HEIGHT];
};
RewindSnapshot rewind_snapshots[REWIND_CAPACITY];
size_t rewind_head = 0;
size_t rewind_count = 0;

struct SaveStateHeader
{
	char magic[8];
	uint32_t version;
	uint32_t cart_ram_size;
	uint32_t rom_size;
	uint64_t rom_hash;
};

struct StaticVertex
{
	float x;
	float y;
	float z;
	uint8_t rgba[4];
};

struct CachedVertex
{
	float x;
	float y;
	float z;
	uint8_t rgba[4];
};
static_assert(sizeof(CachedVertex) == 16, "Unexpected cached vertex layout");

struct VoxelTileCache
{
	uint64_t hash;
	bool valid;
	std::vector<CachedVertex> vertices;
};
VoxelTileCache voxel_tile_cache[VOXEL_TILE_COUNT];

const float palette_presets[PALETTE_COUNT][4][3] =
{
	{
		{0.878f, 0.973f, 0.816f}, {0.533f, 0.753f, 0.439f},
		{0.204f, 0.408f, 0.337f}, {0.031f, 0.094f, 0.125f}
	},
	{
		{0.969f, 0.969f, 0.969f}, {0.710f, 0.710f, 0.710f},
		{0.329f, 0.329f, 0.329f}, {0.000f, 0.000f, 0.000f}
	},
	{
		{0.878f, 1.000f, 0.941f}, {0.604f, 0.859f, 0.796f},
		{0.212f, 0.471f, 0.431f}, {0.043f, 0.141f, 0.149f}
	},
	{
		{1.00f, 0.95f, 0.82f}, {0.68f, 0.83f, 0.69f},
		{0.39f, 0.55f, 0.58f}, {0.25f, 0.21f, 0.32f}
	},
	{
		{1.000f, 0.000f, 0.000f}, {0.710f, 0.000f, 0.000f},
		{0.333f, 0.000f, 0.000f}, {0.000f, 0.000f, 0.000f}
	},
	{
		{0.98f, 0.94f, 0.82f}, {0.68f, 0.82f, 0.63f},
		{0.42f, 0.59f, 0.62f}, {0.22f, 0.30f, 0.37f}
	},
	{
		{1.00f, 0.94f, 0.96f}, {1.00f, 0.67f, 0.80f},
		{0.85f, 0.35f, 0.54f}, {0.38f, 0.12f, 0.29f}
	},
	{
		{0.91f, 0.96f, 0.77f}, {0.62f, 0.74f, 0.41f},
		{0.31f, 0.48f, 0.28f}, {0.11f, 0.25f, 0.22f}
	},
	{
		{1.00f, 0.76f, 0.95f}, {0.82f, 0.35f, 0.85f},
		{0.40f, 0.22f, 0.72f}, {0.09f, 0.08f, 0.25f}
	},
	{
		{1.00f, 1.00f, 1.00f}, {0.85f, 0.85f, 0.83f},
		{0.53f, 0.54f, 0.53f}, {0.13f, 0.13f, 0.12f}
	}
};
static_assert(sizeof(palette_presets) / sizeof(palette_presets[0]) ==
		PALETTE_COUNT, "Palette presets and count must match");

const char *const palette_names[] =
{
	"Classic DMG Green", "GB Pocket Silver", "GB Light Ice Cyan",
	"Warm Amber Sepia", "Virtual Boy Crimson", "SGB Classic Pastel",
	"SGB Kirby Rose", "SGB Zelda Forest", "Midnight Synthwave",
	"Paperwhite E-Ink"
};
static_assert(sizeof(palette_names) / sizeof(palette_names[0]) ==
		PALETTE_COUNT, "Palette names and count must match");
float palette_colors[4][3] =
{
	{0.878f, 0.973f, 0.816f}, {0.533f, 0.753f, 0.439f},
	{0.204f, 0.408f, 0.337f}, {0.031f, 0.094f, 0.125f}
};
int selected_palette = 0;
bool custom_palette_active = false;
bool voxel_3d_mode = true;
float voxel_depth_scale = 1.8f;
float cam_pitch = -26.0f;
float cam_yaw = 20.0f;

struct priv_t
{
	uint8_t *rom;
	size_t rom_size;
	uint8_t *cart_ram;
	size_t cart_ram_size;
};

struct gb_s gb;
struct priv_t priv = {};
std::vector<std::string> rom_files;
std::string status_message;
std::string active_rom_name;
std::string active_rom_path;
bool rom_loaded = false;
bool overlay_open = true;
bool previous_circle_pressed = false;
bool previous_pause_combo = false;
int audio_port = -1;
SceUID audio_mutex = -1;
SceUID audio_thread = -1;
std::atomic<bool> audio_thread_running(false);
int16_t audio_ring[AUDIO_RING_SAMPLES * 2] = {};
size_t audio_ring_read = 0;
size_t audio_ring_write = 0;
uint64_t audio_sample_remainder = 0;
bool audio_master_enabled = false;

struct ApuChannel
{
	bool active;
	bool envelope_active;
	float phase;
	float envelope_volume;
	uint32_t envelope_samples;
	uint16_t lfsr;
};
ApuChannel apu_channels[4] = {};

void reset_audio_apu();
void restore_audio_apu_from_gb();

void sync_apu_status_register()
{
	uint8_t status = audio_master_enabled ? 0x80 : 0;
	for (int channel = 0; channel < 4; channel++)
		if (apu_channels[channel].active)
			status |= static_cast<uint8_t>(1u << channel);
	gb.hram_io[0x26] = status;
}

uint8_t audio_register_value(uint_fast32_t address)
{
	if (address < 0xFF10 || address > 0xFF3F)
		return 0xFF;
	const uint32_t offset = static_cast<uint32_t>(address - 0xFF00);
	uint8_t value = gb.hram_io[offset];
	if (address == 0xFF26)
	{
		value = static_cast<uint8_t>((audio_master_enabled ? 0x80 : 0x00) | 0x70);
		for (int channel = 0; channel < 4; channel++)
			if (apu_channels[channel].active)
				value |= static_cast<uint8_t>(1u << channel);
		return value;
	}
	static const uint8_t read_or_masks[0x30] =
	{
		0x80, 0x3F, 0x00, 0xFF, 0xBF, 0x00, 0x3F, 0x00,
		0xFF, 0xBF, 0x7F, 0xFF, 0x9F, 0xFF, 0xBF, 0x00,
		0xFF, 0x00, 0x00, 0xBF, 0x00, 0x00, 0x70, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
	};
	return static_cast<uint8_t>(value | read_or_masks[address - 0xFF10]);
}

void trigger_apu_channel(int channel)
{
	ApuChannel &state = apu_channels[channel];
	state.active = audio_master_enabled;
	state.phase = 0.0f;
	state.envelope_samples = 0;
	state.lfsr = 0x7FFF;
	const uint32_t envelope_register = channel == 0 ? 0xFF12
			: channel == 1 ? 0xFF17 : channel == 3 ? 0xFF21 : 0;
	if (envelope_register != 0)
	{
		state.envelope_volume = static_cast<float>(
				(gb.hram_io[envelope_register - 0xFF00] >> 4) & 0x0F);
		state.envelope_active =
				(gb.hram_io[envelope_register - 0xFF00] & 0x07) != 0;
	}
	else
	{
		state.envelope_volume = 15.0f;
		state.envelope_active = false;
	}
	if (channel == 2)
		state.active = state.active && (gb.hram_io[0x1A] & 0x80) != 0;
	else
		state.active = state.active
				&& (gb.hram_io[envelope_register - 0xFF00] & 0xF8) != 0;
	sync_apu_status_register();
}

void write_audio_register(uint_fast32_t address, uint8_t value)
{
	if (address < 0xFF10 || address > 0xFF3F)
		return;
	const uint32_t offset = static_cast<uint32_t>(address - 0xFF00);
	if (address == 0xFF26)
	{
		audio_master_enabled = (value & 0x80) != 0;
		gb.hram_io[offset] = audio_master_enabled ? 0x80 : 0;
		if (!audio_master_enabled)
		{
			for (int channel = 0; channel < 4; channel++)
				apu_channels[channel].active = false;
		}
		sync_apu_status_register();
		return;
	}

	const bool wave_ram = address >= 0xFF30;
	if (!audio_master_enabled && !wave_ram)
		return;
	gb.hram_io[offset] = value;
	if (address == 0xFF14 && (value & 0x80))
		trigger_apu_channel(0);
	else if (address == 0xFF19 && (value & 0x80))
		trigger_apu_channel(1);
	else if (address == 0xFF1E && (value & 0x80))
		trigger_apu_channel(2);
	else if (address == 0xFF23 && (value & 0x80))
		trigger_apu_channel(3);
}

void reset_audio_apu()
{
	std::memset(apu_channels, 0, sizeof(apu_channels));
	audio_master_enabled = false;
	audio_sample_remainder = 0;
	if (audio_mutex >= 0 && sceKernelLockMutex(audio_mutex, 1, NULL) >= 0)
	{
		audio_ring_read = 0;
		audio_ring_write = 0;
		sceKernelUnlockMutex(audio_mutex, 1);
	}
}

void restore_audio_apu_from_gb()
{
	reset_audio_apu();
	audio_master_enabled = (gb.hram_io[0x26] & 0x80) != 0;
	for (int channel = 0; channel < 4; channel++)
	{
		apu_channels[channel].active =
				(gb.hram_io[0x26] & (1u << channel)) != 0;
		apu_channels[channel].lfsr = 0x7FFF;
		const uint32_t envelope_register =
				channel == 0 ? 0x12 : channel == 1 ? 0x17 :
				channel == 3 ? 0x21 : 0;
		if (envelope_register != 0)
		{
			apu_channels[channel].envelope_volume =
					static_cast<float>((gb.hram_io[envelope_register] >> 4) & 0x0F);
			apu_channels[channel].envelope_active =
					(gb.hram_io[envelope_register] & 0x07) != 0;
		}
	}
}

float apu_square_sample(int channel)
{
	const uint32_t duty_register = channel == 0 ? 0x11 : 0x16;
	const uint32_t low_frequency_register = channel == 0 ? 0x13 : 0x18;
	const uint32_t high_frequency_register = channel == 0 ? 0x14 : 0x19;
	const uint16_t frequency = static_cast<uint16_t>(
			gb.hram_io[low_frequency_register] |
			((gb.hram_io[high_frequency_register] & 0x07) << 8));
	const float frequency_hz = 131072.0f / (2048.0f - frequency);
	ApuChannel &state = apu_channels[channel];
	state.phase += frequency_hz / AUDIO_SAMPLE_RATE;
	if (state.phase >= 1.0f)
		state.phase -= std::floor(state.phase);
	static const float duty_levels[4] = {0.125f, 0.25f, 0.5f, 0.75f};
	const float duty = duty_levels[(gb.hram_io[duty_register] >> 6) & 3];
	return state.phase < duty ? 1.0f : -1.0f;
}

float apu_wave_sample()
{
	const uint16_t frequency = static_cast<uint16_t>(
			gb.hram_io[0x1D] | ((gb.hram_io[0x1E] & 0x07) << 8));
	const float frequency_hz = 65536.0f / (2048.0f - frequency);
	ApuChannel &state = apu_channels[2];
	state.phase += frequency_hz / AUDIO_SAMPLE_RATE;
	if (state.phase >= 1.0f)
		state.phase -= std::floor(state.phase);
	const int sample_index = static_cast<int>(state.phase * 32.0f) & 31;
	const uint8_t wave_byte = gb.hram_io[0x30 + sample_index / 2];
	const int nibble = sample_index & 1 ? wave_byte & 0x0F : wave_byte >> 4;
	const int output_level = (gb.hram_io[0x1C] >> 5) & 0x03;
	if (output_level == 0)
		return 0.0f;
	return (static_cast<float>(nibble >> (output_level - 1)) - 7.5f) / 7.5f;
}

float apu_noise_sample()
{
	static const float divisors[8] = {8.0f, 16.0f, 32.0f, 48.0f,
			64.0f, 80.0f, 96.0f, 112.0f};
	const uint8_t noise = gb.hram_io[0x22];
	const float frequency_hz = 524288.0f /
			(divisors[noise & 0x07] * (1u << (((noise >> 4) & 0x0F) + 1)));
	ApuChannel &state = apu_channels[3];
	state.phase += frequency_hz / AUDIO_SAMPLE_RATE;
	while (state.phase >= 1.0f)
	{
		state.phase -= 1.0f;
		const uint16_t xor_bit = (state.lfsr ^ (state.lfsr >> 1)) & 1;
		state.lfsr = static_cast<uint16_t>((state.lfsr >> 1) | (xor_bit << 14));
		if (noise & 0x08)
			state.lfsr = static_cast<uint16_t>((state.lfsr & ~(1u << 6))
					| (xor_bit << 6));
	}
	return (state.lfsr & 1) ? -1.0f : 1.0f;
}

float apu_channel_sample(int channel)
{
	ApuChannel &state = apu_channels[channel];
	if (!audio_master_enabled || !state.active)
		return 0.0f;
	const uint32_t envelope_register =
			channel == 0 ? 0x12 : channel == 1 ? 0x17 :
			channel == 3 ? 0x21 : 0;
	float sample;
	if (channel == 0 || channel == 1)
		sample = apu_square_sample(channel);
	else if (channel == 2)
		sample = apu_wave_sample();
	else
		sample = apu_noise_sample();

	if (channel != 2 && state.envelope_active)
	{
		const uint8_t envelope = gb.hram_io[envelope_register];
		const uint32_t period = envelope & 0x07;
		const uint32_t interval = std::max<uint32_t>(1,
				AUDIO_SAMPLE_RATE * period / 64);
		if (++state.envelope_samples >= interval)
		{
			state.envelope_samples = 0;
			const float direction = envelope & 0x08 ? 1.0f : -1.0f;
			state.envelope_volume = std::max(0.0f,
					std::min(15.0f, state.envelope_volume + direction));
			if (state.envelope_volume <= 0.0f || state.envelope_volume >= 15.0f)
				state.envelope_active = false;
		}
	}
	if (channel != 2)
		sample *= state.envelope_volume / 15.0f;
	return sample;
}

void enqueue_audio_samples(const int16_t *samples, size_t count)
{
	if (audio_mutex < 0 || sceKernelLockMutex(audio_mutex, 1, NULL) < 0)
		return;
	for (size_t i = 0; i < count; i++)
	{
		const size_t next = (audio_ring_write + 1) & (AUDIO_RING_SAMPLES - 1);
		if (next == audio_ring_read)
			audio_ring_read = (audio_ring_read + 1) & (AUDIO_RING_SAMPLES - 1);
		audio_ring[audio_ring_write * 2] = samples[i * 2];
		audio_ring[audio_ring_write * 2 + 1] = samples[i * 2 + 1];
		audio_ring_write = next;
	}
	sceKernelUnlockMutex(audio_mutex, 1);
}

void generate_audio_frame(bool fast_forward)
{
	audio_sample_remainder +=
			static_cast<uint64_t>(AUDIO_SAMPLE_RATE) * GB_FRAME_CYCLES;
	const size_t count = static_cast<size_t>(
			audio_sample_remainder / GB_CLOCK_HZ);
	audio_sample_remainder %= GB_CLOCK_HZ;
	int16_t samples[800 * 2] = {};
	const float gain = audio_muted ? 0.0f
			: std::max(0.0f, std::min(1.0f, audio_volume / 100.0f));
	for (size_t i = 0; i < count; i++)
	{
		float channels[4];
		for (int channel = 0; channel < 4; channel++)
			channels[channel] = apu_channel_sample(channel);
		const uint8_t routing = gb.hram_io[0x25];
		const uint8_t volume = gb.hram_io[0x24];
		float left = 0.0f;
		float right = 0.0f;
		for (int channel = 0; channel < 4; channel++)
		{
			if (routing & (1u << (channel + 4)))
				left += channels[channel];
			if (routing & (1u << channel))
				right += channels[channel];
		}
		left *= (static_cast<float>(((volume >> 4) & 0x07) + 1) / 8.0f)
				* gain * 5000.0f;
		right *= (static_cast<float>((volume & 0x07) + 1) / 8.0f)
				* gain * 5000.0f;
		samples[i * 2] = static_cast<int16_t>(
				std::max(-32768.0f, std::min(32767.0f, left)));
		samples[i * 2 + 1] = static_cast<int16_t>(
				std::max(-32768.0f, std::min(32767.0f, right)));
	}
	sync_apu_status_register();
	if (!fast_forward)
		enqueue_audio_samples(samples, count);
}

int audio_output_thread(SceSize, void *)
{
	int16_t block[AUDIO_BLOCK_SAMPLES * 2];
	while (audio_thread_running.load())
	{
		size_t copied = 0;
		if (audio_mutex >= 0 && sceKernelLockMutex(audio_mutex, 1, NULL) >= 0)
		{
			while (copied < AUDIO_BLOCK_SAMPLES &&
					audio_ring_read != audio_ring_write)
			{
				block[copied * 2] = audio_ring[audio_ring_read * 2];
				block[copied * 2 + 1] = audio_ring[audio_ring_read * 2 + 1];
				audio_ring_read = (audio_ring_read + 1) &
						(AUDIO_RING_SAMPLES - 1);
				copied++;
			}
			sceKernelUnlockMutex(audio_mutex, 1);
		}
		for (size_t i = copied; i < AUDIO_BLOCK_SAMPLES; i++)
			block[i * 2] = block[i * 2 + 1] = 0;
		if (audio_port >= 0)
		{
			const int result = sceAudioOutOutput(audio_port, block);
			if (result < 0)
			{
				sceClibPrintf("sceAudioOutOutput failed: 0x%08X\n", result);
				break;
			}
		}
	}
	audio_thread_running.store(false);
	return sceKernelExitDeleteThread(0);
}

bool initialize_audio_output()
{
	audio_port = sceAudioOutOpenPort(SCE_AUDIO_OUT_PORT_TYPE_BGM,
			AUDIO_BLOCK_SAMPLES, AUDIO_SAMPLE_RATE, SCE_AUDIO_OUT_MODE_STEREO);
	if (audio_port < 0)
	{
		sceClibPrintf("sceAudioOutOpenPort failed: 0x%08X\n", audio_port);
		return false;
	}
	audio_mutex = sceKernelCreateMutex("vita-gb-audio", 0, 1, NULL);
	if (audio_mutex < 0)
	{
		sceClibPrintf("Could not create audio queue mutex: 0x%08X\n", audio_mutex);
		sceAudioOutReleasePort(audio_port);
		audio_port = -1;
		return false;
	}
	audio_thread_running.store(true);
	audio_thread = sceKernelCreateThread("vita-gb-audio", audio_output_thread,
			0x10000100, 0x10000, 0, 0, NULL);
	if (audio_thread < 0)
	{
		sceClibPrintf("Could not create audio thread: 0x%08X\n", audio_thread);
		audio_thread_running.store(false);
		sceKernelDeleteMutex(audio_mutex);
		audio_mutex = -1;
		sceAudioOutReleasePort(audio_port);
		audio_port = -1;
		return false;
	}
	const int result = sceKernelStartThread(audio_thread, 0, NULL);
	if (result < 0)
	{
		sceClibPrintf("Could not start audio thread: 0x%08X\n", result);
		audio_thread_running.store(false);
		sceKernelDeleteThread(audio_thread);
		audio_thread = -1;
		sceKernelDeleteMutex(audio_mutex);
		audio_mutex = -1;
		sceAudioOutReleasePort(audio_port);
		audio_port = -1;
		return false;
	}
	return true;
}

void shutdown_audio_output()
{
	if (audio_thread >= 0)
	{
		audio_thread_running.store(false);
		sceKernelWaitThreadEnd(audio_thread, NULL, NULL);
		sceKernelDeleteThread(audio_thread);
		audio_thread = -1;
	}
	if (audio_port >= 0)
	{
		sceAudioOutReleasePort(audio_port);
		audio_port = -1;
	}
	if (audio_mutex >= 0)
	{
		sceKernelDeleteMutex(audio_mutex);
		audio_mutex = -1;
	}
}

uint8_t gb_rom_read(struct gb_s *emulator, const uint_fast32_t address)
{
	const struct priv_t *const context =
			static_cast<const struct priv_t *>(emulator->direct.priv);
	if (context->rom != NULL && address < context->rom_size)
		return context->rom[address];
	return 0xFF;
}

uint8_t gb_cart_ram_read(struct gb_s *emulator, const uint_fast32_t address)
{
	const struct priv_t *const context =
			static_cast<const struct priv_t *>(emulator->direct.priv);
	if (context->cart_ram != NULL && address < context->cart_ram_size)
		return context->cart_ram[address];
	return 0xFF;
}

void gb_cart_ram_write(struct gb_s *emulator, const uint_fast32_t address,
		const uint8_t value)
{
	const struct priv_t *const context =
			static_cast<const struct priv_t *>(emulator->direct.priv);
	if (context->cart_ram != NULL && address < context->cart_ram_size)
		context->cart_ram[address] = value;
}

void gb_error(struct gb_s *emulator, const enum gb_error_e error,
		const uint16_t address)
{
	(void)emulator;
	std::printf("Peanut-GB error %d at $%04X\n", error, address);
	sceKernelExitProcess(1);
	std::abort();
}

void lcd_draw_line(struct gb_s *emulator, const uint8_t pixels[160],
		const uint_fast8_t line)
{
	(void)emulator;
	if (line >= LCD_HEIGHT)
		return;
	for (unsigned int x = 0; x < LCD_WIDTH; x++)
		lcd_pixels[line * LCD_WIDTH + x] = pixels[x] & 3;
}

bool ensure_directory(const char *path)
{
	if (sceIoMkdir(path, 0777) == 0)
		return true;

	SceIoStat stat = {};
	return sceIoGetstat(path, &stat) >= 0 && SCE_S_ISDIR(stat.st_mode);
}

bool ensure_rom_directory()
{
	if (!ensure_directory("ux0:/data/peanutgb"))
	{
		status_message = "Could not create ux0:/data/peanutgb";
		return false;
	}
	if (!ensure_directory(ROM_DIRECTORY))
	{
		status_message = "Could not create ROM directory";
		return false;
	}
	return true;
}

bool ensure_data_directories()
{
	return ensure_rom_directory()
			&& ensure_directory(SAVE_DIRECTORY)
			&& ensure_directory(STATE_DIRECTORY);
}

std::string rom_basename(const std::string &path)
{
	const size_t slash = path.find_last_of('/');
	const size_t start = slash == std::string::npos ? 0 : slash + 1;
	const size_t dot = path.find_last_of('.');
	return path.substr(start,
			dot == std::string::npos || dot < start ? std::string::npos : dot - start);
}

std::string battery_save_path(const std::string &path)
{
	return std::string(SAVE_DIRECTORY) + "/" + rom_basename(path) + ".sav";
}

std::string save_state_path(const std::string &path, size_t slot)
{
	char suffix[8];
	std::snprintf(suffix, sizeof(suffix), ".ss%u",
			static_cast<unsigned int>(slot));
	return std::string(STATE_DIRECTORY) + "/" + rom_basename(path) + suffix;
}

bool is_game_boy_rom(const char *filename)
{
	const char *extension = std::strrchr(filename, '.');
	if (extension == NULL)
		return false;
	if (std::strlen(extension) != 3 && std::strlen(extension) != 4)
		return false;
	char normalized[5] = {};
	const size_t length = std::strlen(extension);
	for (size_t i = 0; i < length; i++)
		normalized[i] = static_cast<char>(
				std::tolower(static_cast<unsigned char>(extension[i])));
	return std::strcmp(normalized, ".gb") == 0
			|| std::strcmp(normalized, ".gbc") == 0;
}

bool scan_roms()
{
	std::vector<std::string> found;
	for (size_t root = 0;
			root < sizeof(ROM_DIRECTORIES) / sizeof(ROM_DIRECTORIES[0]); root++)
	{
		SceUID directory = sceIoDopen(ROM_DIRECTORIES[root]);
		if (directory < 0)
			continue;
		SceIoDirent entry = {};
		int result;
		while ((result = sceIoDread(directory, &entry)) > 0)
		{
			if (!SCE_S_ISDIR(entry.d_stat.st_mode)
					&& is_game_boy_rom(entry.d_name))
			{
				const std::string path = std::string(ROM_DIRECTORIES[root])
						+ "/" + entry.d_name;
				if (std::find(found.begin(), found.end(), path) == found.end())
				{
					found.push_back(path);
					sceClibPrintf("ROM found: %s\n", path.c_str());
				}
			}
			entry = {};
		}
		const int close_result = sceIoDclose(directory);
		if (result < 0 || close_result < 0)
		{
			status_message = "Error reading ROM directory";
			return false;
		}
	}

	std::sort(found.begin(), found.end());
	rom_files.swap(found);
	sceClibPrintf("ROM scan complete: %d file(s)\n",
			static_cast<int>(rom_files.size()));
	if (rom_files.empty())
		status_message = "No ROMs found in the supported directories";
	else
		status_message.clear();
	return true;
}

bool read_file(const char *path, uint8_t **data, size_t *size)
{
	SceUID file = sceIoOpen(path, SCE_O_RDONLY, 0);
	if (file < 0)
	{
		status_message = std::string("Could not open ROM: ") + path;
		return false;
	}

	const SceOff file_size = sceIoLseek(file, 0, SCE_SEEK_END);
	if (file_size < 0 || file_size < 0x8000 ||
			static_cast<uint64_t>(file_size) > MAX_ROM_SIZE ||
			sceIoLseek(file, 0, SCE_SEEK_SET) < 0)
	{
		sceIoClose(file);
		status_message = "ROM size is unsupported";
		return false;
	}

	uint8_t *buffer = static_cast<uint8_t *>(std::malloc(
			static_cast<size_t>(file_size)));
	if (buffer == NULL)
	{
		sceIoClose(file);
		status_message = "Not enough memory to load ROM";
		return false;
	}

	size_t offset = 0;
	while (offset < static_cast<size_t>(file_size))
	{
		const SceSSize bytes_read = sceIoRead(file, buffer + offset,
				static_cast<SceSize>(static_cast<size_t>(file_size) - offset));
		if (bytes_read <= 0)
		{
			std::free(buffer);
			sceIoClose(file);
			status_message = "Error reading ROM file";
			return false;
		}
		offset += static_cast<size_t>(bytes_read);
	}

	if (sceIoClose(file) < 0)
	{
		std::free(buffer);
		status_message = "Error closing ROM file";
		return false;
	}

	*data = buffer;
	*size = static_cast<size_t>(file_size);
	return true;
}

bool write_exact_file(const char *path, const void *data, size_t size)
{
	const SceUID file = sceIoOpen(path,
			SCE_O_WRONLY | SCE_O_CREAT | SCE_O_TRUNC, 0777);
	if (file < 0)
	{
		status_message = std::string("Could not open save file: ") + path;
		return false;
	}
	size_t offset = 0;
	while (offset < size)
	{
		const SceSSize written = sceIoWrite(file,
				static_cast<const uint8_t *>(data) + offset,
				static_cast<SceSize>(size - offset));
		if (written <= 0)
		{
			sceIoClose(file);
			status_message = std::string("Could not write save file: ") + path;
			return false;
		}
		offset += static_cast<size_t>(written);
	}
	if (sceIoClose(file) < 0)
	{
		status_message = std::string("Could not close save file: ") + path;
		return false;
	}
	return true;
}

bool load_battery_ram(const std::string &rom_path, uint8_t *ram, size_t size)
{
	if (size == 0)
		return true;
	const std::string path = battery_save_path(rom_path);
	SceIoStat stat = {};
	if (sceIoGetstat(path.c_str(), &stat) < 0)
		return true;
	if (stat.st_size < 0 || static_cast<size_t>(stat.st_size) != size)
	{
		status_message = "Battery save size does not match cartridge RAM";
		return false;
	}
	const SceUID file = sceIoOpen(path.c_str(), SCE_O_RDONLY, 0);
	if (file < 0)
	{
		status_message = "Could not open battery save";
		return false;
	}
	size_t offset = 0;
	while (offset < size)
	{
		const SceSSize received = sceIoRead(file, ram + offset,
				static_cast<SceSize>(size - offset));
		if (received <= 0)
		{
			sceIoClose(file);
			status_message = "Could not read battery save";
			return false;
		}
		offset += static_cast<size_t>(received);
	}
	if (sceIoClose(file) < 0)
	{
		status_message = "Could not close battery save";
		return false;
	}
	return true;
}

bool save_battery_ram()
{
	if (!rom_loaded || priv.cart_ram == NULL || priv.cart_ram_size == 0)
		return true;
	return write_exact_file(battery_save_path(active_rom_path).c_str(),
			priv.cart_ram, priv.cart_ram_size);
}

uint64_t current_rom_hash()
{
	uint64_t hash = UINT64_C(14695981039346656037);
	for (size_t i = 0; i < priv.rom_size; i++)
	{
		hash ^= priv.rom[i];
		hash *= UINT64_C(1099511628211);
	}
	return hash;
}

void reset_rewind_buffer();

bool save_state_to_slot(size_t slot)
{
	if (!rom_loaded || slot >= SAVE_SLOT_COUNT)
		return false;
	SaveStateHeader header = {};
	std::memcpy(header.magic, "VITAGBS", 7);
	header.version = SAVE_STATE_VERSION;
	header.cart_ram_size = static_cast<uint32_t>(priv.cart_ram_size);
	header.rom_size = static_cast<uint32_t>(priv.rom_size);
	header.rom_hash = current_rom_hash();
	std::vector<uint8_t> blob(sizeof(header) + sizeof(gb) +
			priv.cart_ram_size + sizeof(lcd_pixels));
	size_t offset = 0;
	std::memcpy(blob.data() + offset, &header, sizeof(header));
	offset += sizeof(header);
	std::memcpy(blob.data() + offset, &gb, sizeof(gb));
	offset += sizeof(gb);
	if (priv.cart_ram_size > 0)
		std::memcpy(blob.data() + offset, priv.cart_ram, priv.cart_ram_size);
	offset += priv.cart_ram_size;
	std::memcpy(blob.data() + offset, lcd_pixels, sizeof(lcd_pixels));
	return write_exact_file(save_state_path(active_rom_path, slot).c_str(),
			blob.data(), blob.size());
}

bool load_state_from_slot(size_t slot)
{
	if (!rom_loaded || slot >= SAVE_SLOT_COUNT)
		return false;
	const std::string path = save_state_path(active_rom_path, slot);
	SceIoStat stat = {};
	if (sceIoGetstat(path.c_str(), &stat) < 0 || stat.st_size < 0)
	{
		status_message = "Save state is empty";
		return false;
	}
	const size_t expected_size = sizeof(SaveStateHeader) + sizeof(gb)
			+ priv.cart_ram_size + sizeof(lcd_pixels);
	if (static_cast<size_t>(stat.st_size) != expected_size)
	{
		status_message = "Save state size is invalid";
		return false;
	}
	const SceUID file = sceIoOpen(path.c_str(), SCE_O_RDONLY, 0);
	if (file < 0)
	{
		status_message = "Could not open save state";
		return false;
	}
	std::vector<uint8_t> blob(expected_size);
	size_t offset = 0;
	while (offset < expected_size)
	{
		const SceSSize received = sceIoRead(file, blob.data() + offset,
				static_cast<SceSize>(expected_size - offset));
		if (received <= 0)
		{
			sceIoClose(file);
			status_message = "Could not read save state";
			return false;
		}
		offset += static_cast<size_t>(received);
	}
	if (sceIoClose(file) < 0)
	{
		status_message = "Could not close save state";
		return false;
	}

	SaveStateHeader header = {};
	std::memcpy(&header, blob.data(), sizeof(header));
	if (std::memcmp(header.magic, "VITAGBS", 7) != 0
			|| header.version != SAVE_STATE_VERSION
			|| header.cart_ram_size != priv.cart_ram_size
			|| header.rom_size != priv.rom_size
			|| header.rom_hash != current_rom_hash())
	{
		status_message = "Save state does not match the loaded ROM";
		return false;
	}
	struct gb_s restored = {};
	std::memcpy(&restored, blob.data() + sizeof(header), sizeof(restored));
	restored.direct.priv = &priv;
	restored.display.lcd_draw_line = lcd_draw_line;
	gb = restored;
	restore_audio_apu_from_gb();
	if (priv.cart_ram_size > 0)
		std::memcpy(priv.cart_ram, blob.data() + sizeof(header) + sizeof(gb),
				priv.cart_ram_size);
	std::memcpy(lcd_pixels, blob.data() + sizeof(header) + sizeof(gb)
			+ priv.cart_ram_size, sizeof(lcd_pixels));
	reset_rewind_buffer();
	status_message.clear();
	return true;
}

void capture_rewind_snapshot()
{
	if (!rom_loaded)
		return;
	RewindSnapshot &snapshot = rewind_snapshots[rewind_head];
	snapshot.state = gb;
	snapshot.state.direct.priv = NULL;
	snapshot.cart_ram.clear();
	if (priv.cart_ram_size > 0)
		snapshot.cart_ram.assign(priv.cart_ram,
				priv.cart_ram + priv.cart_ram_size);
	std::memcpy(snapshot.lcd, lcd_pixels, sizeof(snapshot.lcd));
	rewind_head = (rewind_head + 1) % REWIND_CAPACITY;
	if (rewind_count < REWIND_CAPACITY)
		rewind_count++;
}

void reset_rewind_buffer()
{
	rewind_head = 0;
	rewind_count = 0;
	rewind_capture_counter = 0;
	rewind_playback_counter = 0;
	if (rom_loaded)
		capture_rewind_snapshot();
}

bool pop_rewind_snapshot()
{
	if (rewind_count < 2)
		return false;
	rewind_head = (rewind_head + REWIND_CAPACITY - 1) % REWIND_CAPACITY;
	rewind_count--;
	RewindSnapshot &snapshot = rewind_snapshots[rewind_head];
	gb = snapshot.state;
	gb.direct.priv = &priv;
	gb.display.lcd_draw_line = lcd_draw_line;
	restore_audio_apu_from_gb();
	if (snapshot.cart_ram.size() == priv.cart_ram_size
			&& priv.cart_ram_size > 0)
		std::memcpy(priv.cart_ram, snapshot.cart_ram.data(), priv.cart_ram_size);
	std::memcpy(lcd_pixels, snapshot.lcd, sizeof(snapshot.lcd));
	return true;
}

bool load_rom(const char *path)
{
	uint8_t *new_rom = NULL;
	size_t new_rom_size = 0;
	if (!read_file(path, &new_rom, &new_rom_size))
		return false;
	if (new_rom[0x0148] > 8 || new_rom[0x0149] > 5)
	{
		std::free(new_rom);
		status_message = "ROM has unsupported size codes in its header";
		return false;
	}

	struct priv_t new_priv = {};
	new_priv.rom = new_rom;
	new_priv.rom_size = new_rom_size;

	struct gb_s new_gb = {};
	const enum gb_init_error_e init_result = gb_init(&new_gb, gb_rom_read,
			gb_cart_ram_read, gb_cart_ram_write, gb_error, &new_priv);
	if (init_result != GB_INIT_NO_ERROR)
	{
		std::free(new_rom);
		status_message = "Peanut-GB rejected this ROM";
		return false;
	}

	size_t save_size = 0;
	if (gb_get_save_size_s(&new_gb, &save_size) < 0)
	{
		std::free(new_rom);
		status_message = "Could not determine cartridge RAM size";
		return false;
	}
	if (save_size > 0)
	{
		new_priv.cart_ram = static_cast<uint8_t *>(std::calloc(1, save_size));
		if (new_priv.cart_ram == NULL)
		{
			std::free(new_rom);
			status_message = "Not enough memory for cartridge RAM";
			return false;
		}
		new_priv.cart_ram_size = save_size;
	}
	if (rom_loaded && !save_battery_ram())
	{
		std::free(new_priv.rom);
		std::free(new_priv.cart_ram);
		return false;
	}
	if (!load_battery_ram(path, new_priv.cart_ram, new_priv.cart_ram_size))
	{
		std::free(new_priv.rom);
		std::free(new_priv.cart_ram);
		return false;
	}
	gb_init_lcd(&new_gb, lcd_draw_line);

	std::free(priv.rom);
	std::free(priv.cart_ram);
	priv = new_priv;
	gb = new_gb;
	gb.direct.priv = &priv;
	reset_audio_apu();
	rom_loaded = true;
	overlay_open = false;
	const char *const filename = std::strrchr(path, '/');
	active_rom_name = filename == NULL ? path : filename + 1;
	active_rom_path = path;
	status_message.clear();
	std::memset(lcd_pixels, 0, sizeof(lcd_pixels));
	std::memset(tex_buf, 0, sizeof(tex_buf));
	reset_rewind_buffer();
	return true;
}

void apply_palette_preset(int palette)
{
	if (palette >= 0 && palette < PALETTE_COUNT)
	{
		std::memcpy(palette_colors, palette_presets[palette], sizeof(palette_colors));
		custom_palette_active = false;
	}
}

uint32_t rgba_color(const float color[3])
{
	const uint32_t red = static_cast<uint8_t>(color[0] * 255.0f + 0.5f);
	const uint32_t green = static_cast<uint8_t>(color[1] * 255.0f + 0.5f);
	const uint32_t blue = static_cast<uint8_t>(color[2] * 255.0f + 0.5f);
	return red | (green << 8) | (blue << 16) | 0xFF000000;
}

void update_texture_palette()
{
	for (unsigned int y = 0; y < LCD_HEIGHT; y++)
	{
		for (unsigned int x = 0; x < LCD_WIDTH; x++)
		{
			const uint8_t shade = lcd_pixels[y * LCD_WIDTH + x] & 0x03;
			tex_buf[y][x] = rgba_color(palette_colors[shade]);
		}
	}
}

ImU32 palette_draw_color(int shade)
{
	return IM_COL32(
			static_cast<int>(palette_colors[shade][0] * 255.0f + 0.5f),
			static_cast<int>(palette_colors[shade][1] * 255.0f + 0.5f),
			static_cast<int>(palette_colors[shade][2] * 255.0f + 0.5f), 255);
}

struct VoxelPoint
{
	float x;
	float y;
	float z;
};

void emit_voxel_quad(const VoxelPoint &a, const VoxelPoint &b,
		const VoxelPoint &c, const VoxelPoint &d,
		const uint8_t base_color[4], float light)
{
	if (voxel_vertex_count + 6 > MAX_VOXEL_VERTICES)
		return;

	uint8_t color[4];
	for (int channel = 0; channel < 3; channel++)
	{
		const int lit = static_cast<int>(base_color[channel] * light + 0.5f);
		color[channel] = static_cast<uint8_t>(std::min(255, lit));
	}
	color[3] = 255;

	const VoxelPoint *const vertices[6] = {&a, &b, &c, &a, &c, &d};
	for (int i = 0; i < 6; i++)
	{
		const size_t vertex = voxel_vertex_count++;
		voxel_vertices[vertex * 3] = vertices[i]->x;
		voxel_vertices[vertex * 3 + 1] = vertices[i]->y;
		voxel_vertices[vertex * 3 + 2] = vertices[i]->z;
		std::memcpy(&voxel_colors[vertex * 4], color, sizeof(color));
	}
}

void append_static_quad(std::vector<StaticVertex> &vertices,
		const VoxelPoint &a, const VoxelPoint &b, const VoxelPoint &c,
		const VoxelPoint &d, const uint8_t color[3], float light)
{
	const VoxelPoint *const points[6] = {&a, &b, &c, &a, &c, &d};
	for (int i = 0; i < 6; i++)
	{
		StaticVertex vertex = {};
		vertex.x = points[i]->x;
		vertex.y = points[i]->y;
		vertex.z = points[i]->z;
		for (int channel = 0; channel < 3; channel++)
			vertex.rgba[channel] = static_cast<uint8_t>(std::min(255,
					static_cast<int>(color[channel] * light + 0.5f)));
		vertex.rgba[3] = 255;
		vertices.push_back(vertex);
	}
}

void append_static_box(std::vector<StaticVertex> &vertices,
		float x0, float y0, float z0, float x1, float y1, float z1,
		const uint8_t color[3])
{
	append_static_quad(vertices,
			VoxelPoint{x0, y0, z1}, VoxelPoint{x1, y0, z1},
			VoxelPoint{x1, y1, z1}, VoxelPoint{x0, y1, z1}, color, 1.0f);
	append_static_quad(vertices,
			VoxelPoint{x1, y0, z0}, VoxelPoint{x0, y0, z0},
			VoxelPoint{x0, y1, z0}, VoxelPoint{x1, y1, z0}, color, 0.52f);
	append_static_quad(vertices,
			VoxelPoint{x0, y0, z0}, VoxelPoint{x0, y0, z1},
			VoxelPoint{x0, y1, z1}, VoxelPoint{x0, y1, z0}, color, 0.68f);
	append_static_quad(vertices,
			VoxelPoint{x1, y0, z1}, VoxelPoint{x1, y0, z0},
			VoxelPoint{x1, y1, z0}, VoxelPoint{x1, y1, z1}, color, 0.78f);
	append_static_quad(vertices,
			VoxelPoint{x0, y1, z1}, VoxelPoint{x1, y1, z1},
			VoxelPoint{x1, y1, z0}, VoxelPoint{x0, y1, z0}, color, 1.12f);
	append_static_quad(vertices,
			VoxelPoint{x0, y0, z0}, VoxelPoint{x1, y0, z0},
			VoxelPoint{x1, y0, z1}, VoxelPoint{x0, y0, z1}, color, 0.42f);
}

void append_static_button(std::vector<StaticVertex> &vertices,
		float cx, float cy, float radius, float z0, float z1,
		const uint8_t rim[3], const uint8_t face[3])
{
	const int segments = 16;
	for (int i = 0; i < segments; i++)
	{
		const float a0 = static_cast<float>(i) * 6.28318530718f / segments;
		const float a1 = static_cast<float>(i + 1) * 6.28318530718f / segments;
		const float x0 = cx + std::cos(a0) * radius;
		const float y0 = cy + std::sin(a0) * radius;
		const float x1 = cx + std::cos(a1) * radius;
		const float y1 = cy + std::sin(a1) * radius;
		append_static_quad(vertices,
				VoxelPoint{x0, y0, z0}, VoxelPoint{x1, y1, z0},
				VoxelPoint{x1, y1, z1}, VoxelPoint{x0, y0, z1},
				rim, 0.72f);
		append_static_quad(vertices,
				VoxelPoint{cx, cy, z1}, VoxelPoint{x0, y0, z1},
				VoxelPoint{x1, y1, z1}, VoxelPoint{cx, cy, z1},
				face, 1.0f);
	}
}

bool build_static_shell_vbo()
{
	std::vector<StaticVertex> vertices;
	vertices.reserve(4096);
	const uint8_t rim_color[3] = {23, 26, 32};
	const float rim_z0 = -4.5f * voxel_depth_scale;
	const float rim_z1 = 8.5f * voxel_depth_scale;
	append_static_box(vertices, -82.5f, -74.5f, rim_z0,
			-80.0f, 74.5f, rim_z1, rim_color);
	append_static_box(vertices, 80.0f, -74.5f, rim_z0,
			82.5f, 74.5f, rim_z1, rim_color);
	append_static_box(vertices, -80.0f, 72.0f, rim_z0,
			80.0f, 74.5f, rim_z1, rim_color);
	append_static_box(vertices, -80.0f, -74.5f, rim_z0,
			80.0f, -72.0f, rim_z1, rim_color);
	static_rim_vertex_count = static_cast<GLsizei>(vertices.size());

	const uint8_t body[3] = {214, 209, 195};
	const uint8_t body_side[3] = {176, 171, 160};
	const uint8_t bezel[3] = {42, 46, 52};
	const uint8_t screen[3] = {17, 20, 24};
	const uint8_t dpad[3] = {30, 34, 41};
	const uint8_t button_rim[3] = {77, 27, 44};
	const uint8_t button_face[3] = {159, 50, 84};
	const uint8_t menu[3] = {80, 84, 91};
	const uint8_t speaker[3] = {86, 87, 86};
	append_static_box(vertices, -103.0f, -126.0f, -12.0f,
			103.0f, 126.0f, -3.0f, body);
	append_static_box(vertices, -101.0f, -124.0f, -3.1f,
			101.0f, 124.0f, -1.5f, body_side);
	append_static_box(vertices, -89.0f, -57.0f, -1.4f,
			89.0f, 105.0f, -0.5f, bezel);
	append_static_box(vertices, -82.0f, -50.0f, -0.4f,
			82.0f, 98.0f, -0.2f, screen);

	append_static_box(vertices, -67.0f, -87.0f, 0.0f,
			-52.0f, -50.0f, 3.0f, dpad);
	append_static_box(vertices, -78.0f, -76.0f, 0.0f,
			-41.0f, -61.0f, 3.0f, dpad);
	append_static_button(vertices, 56.0f, -63.0f, 11.0f, 0.0f, 4.0f,
			button_rim, button_face);
	append_static_button(vertices, 81.0f, -82.0f, 11.0f, 0.0f, 4.0f,
			button_rim, button_face);
	append_static_box(vertices, -21.0f, -101.0f, -0.5f,
			-2.0f, -95.0f, 2.0f, menu);
	append_static_box(vertices, 3.0f, -101.0f, -0.5f,
			22.0f, -95.0f, 2.0f, menu);
	for (int i = 0; i < 6; i++)
		append_static_box(vertices, 65.0f + i * 5.0f, -108.0f, -0.2f,
				67.0f + i * 5.0f, -96.0f, 0.8f, speaker);

	static_shell_vertex_count = static_cast<GLsizei>(vertices.size());
	glGenBuffers(1, &static_shell_vbo);
	if (static_shell_vbo == 0)
		return false;
	glBindBuffer(GL_ARRAY_BUFFER, static_shell_vbo);
	glBufferData(GL_ARRAY_BUFFER,
			static_cast<GLsizeiptr>(vertices.size() * sizeof(StaticVertex)),
			vertices.data(), GL_STATIC_DRAW);
	glBindBuffer(GL_ARRAY_BUFFER, 0);
	return true;
}

void emit_cached_quad(std::vector<CachedVertex> &vertices,
		const VoxelPoint &a, const VoxelPoint &b, const VoxelPoint &c,
		const VoxelPoint &d, const uint8_t *base_color, float light)
{
	uint8_t color[4];
	for (int channel = 0; channel < 3; channel++)
		color[channel] = static_cast<uint8_t>(std::min(255,
				static_cast<int>(base_color[channel] * light + 0.5f)));
	color[3] = 255;
	const VoxelPoint *const points[6] = {&a, &b, &c, &a, &c, &d};
	for (int i = 0; i < 6; i++)
	{
		CachedVertex vertex = {};
		vertex.x = points[i]->x;
		vertex.y = points[i]->y;
		vertex.z = points[i]->z;
		std::memcpy(vertex.rgba, color, sizeof(color));
		vertices.push_back(vertex);
	}
}

void emit_cached_wall_segment(std::vector<CachedVertex> &vertices, int side,
		float x0, float y0, float x1, float y1,
		float low, float high, const uint8_t *color, float light)
{
	if (high <= low)
		return;
	if (side == 0)
		emit_cached_quad(vertices, VoxelPoint{x0, y0, low},
				VoxelPoint{x0, y0, high}, VoxelPoint{x0, y1, high},
				VoxelPoint{x0, y1, low}, color, light);
	else if (side == 1)
		emit_cached_quad(vertices, VoxelPoint{x1, y0, high},
				VoxelPoint{x1, y0, low}, VoxelPoint{x1, y1, low},
				VoxelPoint{x1, y1, high}, color, light);
	else if (side == 2)
		emit_cached_quad(vertices, VoxelPoint{x0, y1, low},
				VoxelPoint{x0, y1, high}, VoxelPoint{x1, y1, high},
				VoxelPoint{x1, y1, low}, color, light);
	else
		emit_cached_quad(vertices, VoxelPoint{x0, y0, high},
				VoxelPoint{x0, y0, low}, VoxelPoint{x1, y0, low},
				VoxelPoint{x1, y0, high}, color, light);
}

void emit_cached_exposed_wall(std::vector<CachedVertex> &vertices, int side,
		int neighbor_y, int neighbor_x, float x0, float y0,
		float x1, float y1, float z0, float z1,
		const uint8_t *color, float light)
{
	if (neighbor_x < 0 || neighbor_x >= LCD_WIDTH ||
			neighbor_y < 0 || neighbor_y >= LCD_HEIGHT ||
			!voxel_solid[neighbor_y][neighbor_x])
	{
		emit_cached_wall_segment(vertices, side, x0, y0, x1, y1,
				z0, z1, color, light);
		return;
	}
	const float neighbor_z0 = voxel_z0[neighbor_y][neighbor_x];
	const float neighbor_z1 = voxel_z1[neighbor_y][neighbor_x];
	if (neighbor_z1 >= z1)
		return;
	if (neighbor_z1 <= z0 || neighbor_z0 >= z1)
	{
		emit_cached_wall_segment(vertices, side, x0, y0, x1, y1,
				z0, z1, color, light);
		return;
	}
	if (neighbor_z0 > z0)
		emit_cached_wall_segment(vertices, side, x0, y0, x1, y1, z0,
				std::min(neighbor_z0, z1), color, light);
	if (neighbor_z1 < z1)
		emit_cached_wall_segment(vertices, side, x0, y0, x1, y1,
				std::max(neighbor_z1, z0), z1, color, light);
}

uint64_t fnv_mix_byte(uint64_t hash, uint8_t value)
{
	return (hash ^ value) * 1099511628211ull;
}

uint64_t voxel_tile_hash(int tile_x, int tile_y)
{
	uint64_t hash = 14695981039346656037ull;
	hash = fnv_mix_byte(hash, static_cast<uint8_t>(backdrop_mode));
	const uint8_t *const depth_bytes =
			reinterpret_cast<const uint8_t *>(&voxel_depth_scale);
	for (size_t i = 0; i < sizeof(voxel_depth_scale); i++)
		hash = fnv_mix_byte(hash, depth_bytes[i]);
	const uint8_t *const palette_bytes =
			reinterpret_cast<const uint8_t *>(palette_colors);
	for (size_t i = 0; i < sizeof(palette_colors); i++)
		hash = fnv_mix_byte(hash, palette_bytes[i]);

	const int origin_x = tile_x * VOXEL_TILE_SIZE;
	const int origin_y = tile_y * VOXEL_TILE_SIZE;
	for (int y = origin_y - 1; y <= origin_y + VOXEL_TILE_SIZE; y++)
	{
		for (int x = origin_x - 1; x <= origin_x + VOXEL_TILE_SIZE; x++)
		{
			if (x < 0 || x >= LCD_WIDTH || y < 0 || y >= LCD_HEIGHT)
			{
				hash = fnv_mix_byte(hash, 0xFF);
				hash = fnv_mix_byte(hash, 0xFF);
			}
			else
			{
				hash = fnv_mix_byte(hash,
						static_cast<uint8_t>(lcd_pixels[y * LCD_WIDTH + x] & 3));
				hash = fnv_mix_byte(hash,
						gb.display.gb_layer_buffer[y][x]);
			}
		}
	}
	return hash;
}

void build_voxel_mesh()
{
	voxel_vertex_count = 0;
	const float backdrop_z = -4.5f * voxel_depth_scale;
	const float vertical_offset = backdrop_mode == 1 ? 24.0f : 0.0f;
	const uint8_t backdrop_color[4] = {23, 26, 32, 255};
	emit_voxel_quad(
			VoxelPoint{-82.0f, -74.0f + vertical_offset, backdrop_z},
			VoxelPoint{82.0f, -74.0f + vertical_offset, backdrop_z},
			VoxelPoint{82.0f, 74.0f + vertical_offset, backdrop_z},
			VoxelPoint{-82.0f, 74.0f + vertical_offset, backdrop_z},
			backdrop_color, 1.0f);

	for (int y = 0; y < LCD_HEIGHT; y++)
	{
		for (int x = 0; x < LCD_WIDTH; x++)
		{
			const size_t pixel = static_cast<size_t>(y) * LCD_WIDTH + x;
			const uint8_t shade = lcd_pixels[pixel] & 0x03;
			const uint8_t layer = gb.display.gb_layer_buffer[y][x];
			bool bright_dialogue = false;
			if (shade < 3)
			{
				bright_dialogue =
						(y > 0 && (lcd_pixels[(y - 1) * LCD_WIDTH + x] & 3) == 3)
						|| (y + 1 < LCD_HEIGHT &&
								(lcd_pixels[(y + 1) * LCD_WIDTH + x] & 3) == 3)
						|| (x > 0 && (lcd_pixels[y * LCD_WIDTH + x - 1] & 3) == 3)
						|| (x + 1 < LCD_WIDTH &&
								(lcd_pixels[y * LCD_WIDTH + x + 1] & 3) == 3);
			}

			if (layer == LAYER_OBJ)
			{
				voxel_solid[y][x] = 1;
				voxel_z0[y][x] = 5.0f * voxel_depth_scale;
				voxel_z1[y][x] = 9.5f * voxel_depth_scale;
			}
			else if (layer == LAYER_WINDOW || bright_dialogue)
			{
				voxel_solid[y][x] = 1;
				voxel_z0[y][x] = 3.6f * voxel_depth_scale;
				voxel_z1[y][x] = 5.4f * voxel_depth_scale;
			}
			else
			{
				voxel_solid[y][x] = 1;
				voxel_z0[y][x] = 0.0f;
			voxel_z1[y][x] = (shade * 1.2f) * voxel_depth_scale;
			}

			for (int channel = 0; channel < 3; channel++)
				voxel_base_colors[y][x][channel] =
						static_cast<uint8_t>(palette_colors[shade][channel] *
								255.0f + 0.5f);
			voxel_base_colors[y][x][3] = 255;
		}
	}

	for (int tile_y = 0; tile_y < VOXEL_TILE_ROWS; tile_y++)
	{
		for (int tile_x = 0; tile_x < VOXEL_TILE_COLUMNS; tile_x++)
		{
			VoxelTileCache &cache =
					voxel_tile_cache[tile_y * VOXEL_TILE_COLUMNS + tile_x];
			const uint64_t hash = voxel_tile_hash(tile_x, tile_y);
			if (!cache.valid || cache.hash != hash)
			{
				cache.vertices.clear();
				const int first_x = tile_x * VOXEL_TILE_SIZE;
				const int first_y = tile_y * VOXEL_TILE_SIZE;
				bool visited[VOXEL_TILE_SIZE][VOXEL_TILE_SIZE] = {};
				for (int ly = 0; ly < VOXEL_TILE_SIZE; ly++)
				{
					for (int lx = 0; lx < VOXEL_TILE_SIZE; lx++)
					{
						const int y = first_y + ly;
						const int x = first_x + lx;
						if (visited[ly][lx] || !voxel_solid[y][x])
							continue;
						const float z0 = voxel_z0[y][x];
						const float z1 = voxel_z1[y][x];
						const uint8_t *const color = voxel_base_colors[y][x];
						int rw = 1;
						while (lx + rw < VOXEL_TILE_SIZE && !visited[ly][lx + rw] &&
						       voxel_solid[y][x + rw] &&
						       voxel_z0[y][x + rw] == z0 && voxel_z1[y][x + rw] == z1 &&
						       std::memcmp(voxel_base_colors[y][x + rw], color, 3) == 0)
							rw++;
						int rh = 1;
						while (ly + rh < VOXEL_TILE_SIZE)
						{
							bool row_ok = true;
							for (int dx = 0; dx < rw; dx++)
							{
								if (visited[ly + rh][lx + dx] || !voxel_solid[y + rh][x + dx] ||
								    voxel_z0[y + rh][x + dx] != z0 || voxel_z1[y + rh][x + dx] != z1 ||
								    std::memcmp(voxel_base_colors[y + rh][x + dx], color, 3) != 0)
								{ row_ok = false; break; }
							}
							if (!row_ok) break;
							rh++;
						}
						for (int dy = 0; dy < rh; dy++)
							for (int dx = 0; dx < rw; dx++)
								visited[ly + dy][lx + dx] = true;

						const float x0 = -80.0f + static_cast<float>(x);
						const float x1 = -80.0f + static_cast<float>(x + rw);
						const float y0 = 72.0f - static_cast<float>(y + rh) + vertical_offset;
						const float y1 = 72.0f - static_cast<float>(y) + vertical_offset;
						emit_cached_quad(cache.vertices, VoxelPoint{x0, y0, z1}, VoxelPoint{x1, y0, z1}, VoxelPoint{x1, y1, z1}, VoxelPoint{x0, y1, z1}, color, 1.0f);
						if (z1 > z0 && gb.display.gb_layer_buffer[y][x] != LAYER_BG)
		{
			emit_cached_exposed_wall(cache.vertices, 0, y, x - 1, x0, y0, x0, y1, z0, z1, color, 0.72f);
			emit_cached_exposed_wall(cache.vertices, 1, y, x + rw, x1, y0, x1, y1, z0, z1, color, 0.82f);
			emit_cached_exposed_wall(cache.vertices, 2, y - 1, x, x0, y1, x1, y1, z0, z1, color, 1.08f);
			emit_cached_exposed_wall(cache.vertices, 3, y + rh, x, x0, y0, x1, y0, z0, z1, color, 0.56f);
		}
					}
				}
				cache.hash = hash;
				cache.valid = true;
			}

			for (const CachedVertex &vertex : cache.vertices)
			{
				if (voxel_vertex_count >= MAX_VOXEL_VERTICES)
					break;
				const size_t index = voxel_vertex_count++;
				voxel_vertices[index * 3] = vertex.x;
				voxel_vertices[index * 3 + 1] = vertex.y;
				voxel_vertices[index * 3 + 2] = vertex.z;
				std::memcpy(&voxel_colors[index * 4], vertex.rgba,
						sizeof(vertex.rgba));
			}
		}
	}
}

void draw_voxel_frame()
{
	const float near_plane = 1.0f;
	const float top = 0.41421356237f * near_plane;
	const float right = top * (960.0f / 544.0f);
	glUseProgram(0);
	glDisable(GL_TEXTURE_2D);
	glDisable(GL_BLEND);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LEQUAL);
	glDepthMask(GL_TRUE);
	glEnable(GL_CULL_FACE);
	glCullFace(GL_BACK);
	glFrontFace(GL_CCW);

	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glFrustum(-right, right, -top, top, near_plane, 500.0f);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	const float base_distance = backdrop_mode == 1 ? 320.0f : 212.0f;
	const float camera_distance = std::max(120.0f,
			std::min(420.0f, base_distance - cam_zoom));
	glTranslatef(0.0f, backdrop_mode == 0 ? 2.0f : 0.0f,
			-camera_distance);
	glRotatef(std::max(-70.0f, std::min(70.0f, cam_yaw + gyro_yaw_offset)),
			0.0f, 1.0f, 0.0f);
	glRotatef(std::max(-70.0f, std::min(70.0f, cam_pitch + gyro_pitch_offset)),
			1.0f, 0.0f, 0.0f);

	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_COLOR_ARRAY);
	if (static_shell_vbo != 0)
	{
		glBindBuffer(GL_ARRAY_BUFFER, static_shell_vbo);
		glVertexPointer(3, GL_FLOAT, sizeof(StaticVertex),
				reinterpret_cast<const void *>(offsetof(StaticVertex, x)));
		glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(StaticVertex),
				reinterpret_cast<const void *>(offsetof(StaticVertex, rgba)));
		if (backdrop_mode == 0 && static_rim_vertex_count > 0)
			glDrawArrays(GL_TRIANGLES, 0, static_rim_vertex_count);
		else if (backdrop_mode == 1)
			glDrawArrays(GL_TRIANGLES, static_rim_vertex_count,
					static_shell_vertex_count - static_rim_vertex_count);
	}

	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
	static int vbo_index = 2;
	vbo_index = (vbo_index + 1) % 3;
	if (dynamic_voxel_vbos[vbo_index] != 0)
	{
		glBindBuffer(GL_ARRAY_BUFFER, dynamic_voxel_vbos[vbo_index]);
		glBufferData(GL_ARRAY_BUFFER,
				static_cast<GLsizeiptr>(voxel_vertex_count *
						(sizeof(float) * 3 + sizeof(uint32_t))),
				NULL, GL_STREAM_DRAW);
		glBufferSubData(GL_ARRAY_BUFFER, 0,
				static_cast<GLsizeiptr>(voxel_vertex_count * 3 * sizeof(float)),
				voxel_vertices);
		glBufferSubData(GL_ARRAY_BUFFER,
				static_cast<GLintptr>(voxel_vertex_count * 3 * sizeof(float)),
				static_cast<GLsizeiptr>(voxel_vertex_count * 4),
				voxel_colors);
		glVertexPointer(3, GL_FLOAT, 0, 0);
		glColorPointer(4, GL_UNSIGNED_BYTE, 0,
				reinterpret_cast<const void *>(voxel_vertex_count * 3 *
						sizeof(float)));
	}
	else
	{
		glVertexPointer(3, GL_FLOAT, 0, voxel_vertices);
		glColorPointer(4, GL_UNSIGNED_BYTE, 0, voxel_colors);
	}

	// vitaGL's progressive U16 index buffer is limited to 0xC000 vertices.
	for (size_t first = 0; first < voxel_vertex_count;
			first += MAX_VOXEL_BATCH_VERTICES)
	{
		size_t count = std::min(MAX_VOXEL_BATCH_VERTICES,
				voxel_vertex_count - first);
		count -= count % 3;
		if (dynamic_voxel_vbos[vbo_index] != 0)
		{
			const uintptr_t vertex_offset = first * 3 * sizeof(float);
			const uintptr_t color_offset = voxel_vertex_count * 3 *
					sizeof(float) + first * 4;
			glVertexPointer(3, GL_FLOAT, 0,
					reinterpret_cast<const void *>(vertex_offset));
			glColorPointer(4, GL_UNSIGNED_BYTE, 0,
					reinterpret_cast<const void *>(color_offset));
		}
		else
		{
			glVertexPointer(3, GL_FLOAT, 0, &voxel_vertices[first * 3]);
			glColorPointer(4, GL_UNSIGNED_BYTE, 0, &voxel_colors[first * 4]);
		}
		glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(count));
	}

	glBindBuffer(GL_ARRAY_BUFFER, 0);
	glDisableClientState(GL_COLOR_ARRAY);
	glDisableClientState(GL_VERTEX_ARRAY);
}

void apply_handheld_theme()
{
	ImGuiStyle &style = ImGui::GetStyle();
	style.WindowRounding = 0.0f;
	style.WindowBorderSize = 0.0f;
	style.ChildRounding = 8.0f;
	style.ChildBorderSize = 1.0f;
	style.FrameRounding = 6.0f;
	style.FrameBorderSize = 1.0f;
	style.WindowPadding = ImVec2(20.0f, 16.0f);
	style.FramePadding = ImVec2(16.0f, 10.0f);
	style.ItemSpacing = ImVec2(14.0f, 12.0f);
	style.ItemInnerSpacing = ImVec2(8.0f, 6.0f);
	style.ScrollbarSize = 16.0f;

	style.Colors[ImGuiCol_Text] = ImVec4(0.90f, 0.92f, 0.96f, 1.00f);
	style.Colors[ImGuiCol_TextDisabled] = ImVec4(0.57f, 0.61f, 0.69f, 1.00f);
	style.Colors[ImGuiCol_WindowBg] = ImVec4(0.055f, 0.067f, 0.090f, 0.88f);
	style.Colors[ImGuiCol_ChildBg] = ImVec4(0.094f, 0.110f, 0.141f, 1.00f);
	style.Colors[ImGuiCol_PopupBg] = ImVec4(0.094f, 0.110f, 0.141f, 1.00f);
	style.Colors[ImGuiCol_Border] = ImVec4(0.165f, 0.192f, 0.251f, 1.00f);
	style.Colors[ImGuiCol_FrameBg] = ImVec4(0.094f, 0.110f, 0.141f, 1.00f);
	style.Colors[ImGuiCol_FrameBgHovered] = ImVec4(0.125f, 0.157f, 0.196f, 1.00f);
	style.Colors[ImGuiCol_FrameBgActive] = ImVec4(0.157f, 0.188f, 0.231f, 1.00f);
	style.Colors[ImGuiCol_TitleBg] = ImVec4(0.094f, 0.110f, 0.141f, 1.00f);
	style.Colors[ImGuiCol_TitleBgActive] = ImVec4(0.094f, 0.110f, 0.141f, 1.00f);
	style.Colors[ImGuiCol_Button] = ImVec4(0.094f, 0.110f, 0.141f, 1.00f);
	style.Colors[ImGuiCol_ButtonHovered] = ImVec4(0.078f, 0.431f, 0.392f, 1.00f);
	style.Colors[ImGuiCol_ButtonActive] = ImVec4(0.078f, 0.722f, 0.651f, 1.00f);
	style.Colors[ImGuiCol_Header] = ImVec4(0.078f, 0.722f, 0.651f, 0.20f);
	style.Colors[ImGuiCol_HeaderHovered] = ImVec4(0.078f, 0.722f, 0.651f, 0.30f);
	style.Colors[ImGuiCol_HeaderActive] = ImVec4(0.078f, 0.722f, 0.651f, 0.40f);
	style.Colors[ImGuiCol_CheckMark] = ImVec4(0.078f, 0.722f, 0.651f, 1.00f);
	style.Colors[ImGuiCol_SliderGrab] = ImVec4(0.078f, 0.722f, 0.651f, 0.90f);
	style.Colors[ImGuiCol_SliderGrabActive] = ImVec4(0.078f, 0.722f, 0.651f, 1.00f);
	style.Colors[ImGuiCol_Separator] = ImVec4(0.165f, 0.192f, 0.251f, 1.00f);
	style.Colors[ImGuiCol_ScrollbarBg] = ImVec4(0.055f, 0.067f, 0.090f, 1.00f);
	style.Colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.20f, 0.24f, 0.31f, 1.00f);
	style.Colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.29f, 0.34f, 0.43f, 1.00f);
	style.Colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.078f, 0.722f, 0.651f, 1.00f);
}

std::string clean_rom_title(const std::string &filename)
{
	size_t title_end = filename.size();
	if (title_end >= 4 &&
			std::tolower(static_cast<unsigned char>(filename[title_end - 4])) == '.'
			&& std::tolower(static_cast<unsigned char>(filename[title_end - 3])) == 'g'
			&& std::tolower(static_cast<unsigned char>(filename[title_end - 2])) == 'b'
			&& std::tolower(static_cast<unsigned char>(filename[title_end - 1])) == 'c')
		title_end -= 4;
	else if (title_end >= 3 &&
			std::tolower(static_cast<unsigned char>(filename[title_end - 3])) == '.'
			&& std::tolower(static_cast<unsigned char>(filename[title_end - 2])) == 'g'
			&& std::tolower(static_cast<unsigned char>(filename[title_end - 1])) == 'b')
		title_end -= 3;

	const size_t metadata_start = filename.find('(');
	if (metadata_start != std::string::npos && metadata_start < title_end)
		title_end = metadata_start;

	std::string title = filename.substr(0, title_end);
	while (!title.empty() &&
			std::isspace(static_cast<unsigned char>(title.back())))
		title.pop_back();
	size_t first = 0;
	while (first < title.size() &&
			std::isspace(static_cast<unsigned char>(title[first])))
		first++;
	title.erase(0, first);
	return title.empty() ? "Untitled ROM" : title;
}

std::string fit_text_to_width(const std::string &text, float max_width)
{
	if (ImGui::CalcTextSize(text.c_str()).x <= max_width)
		return text;

	const std::string ellipsis = "...";
	const float ellipsis_width = ImGui::CalcTextSize(ellipsis.c_str()).x;
	if (max_width < ellipsis_width)
		return "";

	size_t prefix_end = 0;
	size_t next = 0;
	while (next < text.size())
	{
		const unsigned char first = static_cast<unsigned char>(text[next]);
		size_t character_size = 1;
		if ((first & 0xE0) == 0xC0)
			character_size = 2;
		else if ((first & 0xF0) == 0xE0)
			character_size = 3;
		else if ((first & 0xF8) == 0xF0)
			character_size = 4;
		next = std::min(next + character_size, text.size());
		if (ImGui::CalcTextSize(text.c_str(), text.c_str() + next).x +
				ellipsis_width > max_width)
			break;
		prefix_end = next;
	}

	std::string result = text.substr(0, prefix_end);
	while (!result.empty() &&
			std::isspace(static_cast<unsigned char>(result.back())))
		result.pop_back();
	return result + ellipsis;
}

void motion_angles(const SceMotionState &state, float *pitch, float *yaw);

void draw_rom_dashboard()
{
	ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(960.0f, 544.0f), ImGuiCond_Always);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
	ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
	const ImGuiWindowFlags overlay_flags =
			ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
			ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
			ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus |
			ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
	if (ImGui::Begin("vita-dashboard-overlay", NULL, overlay_flags))
	{
		ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(0.0f, 0.0f),
				ImVec2(960.0f, 544.0f), IM_COL32(14, 17, 23, 224));

		ImGui::SetCursorScreenPos(ImVec2(30.0f, 30.0f));
		if (ImGui::BeginChild("dashboard", ImVec2(900.0f, 484.0f), true,
				ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse))
		{
			ImGui::TextColored(ImVec4(0.90f, 0.92f, 0.96f, 1.0f),
					"VITA PEANUT-GB");

			std::string active_title = rom_loaded ?
					clean_rom_title(active_rom_name) : "No Game Loaded";
			const float status_max_width = ImGui::GetWindowWidth() * 0.48f;
			active_title = fit_text_to_width(active_title, status_max_width);
			const float status_width = ImGui::CalcTextSize(active_title.c_str()).x;
			ImGui::SameLine(ImGui::GetWindowWidth() -
					ImGui::GetStyle().WindowPadding.x - status_width);
			ImGui::TextColored(ImVec4(0.078f, 0.722f, 0.651f, 1.0f),
					"%s", active_title.c_str());
			ImGui::Separator();

			if (ImGui::BeginChild("dashboard-columns", ImVec2(0.0f, -48.0f),
					false, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse))
			{
				const float column_area_width = ImGui::GetContentRegionAvailWidth();
				ImGui::Columns(2, "library-controls-columns", true);
				ImGui::SetColumnWidth(0, column_area_width * 0.52f);

				ImGui::TextColored(ImVec4(0.90f, 0.92f, 0.96f, 1.0f), "Library");
				ImGui::SameLine();
				if (ImGui::Button("Refresh"))
					scan_roms();

				if (ImGui::BeginChild("rom-list", ImVec2(0.0f, 0.0f), true))
				{
					if (rom_files.empty())
						ImGui::TextDisabled("No .gb or .GB ROMs found.");
					for (size_t i = 0; i < rom_files.size(); i++)
					{
						const std::string &filename = rom_files[i];
						const std::string display_name = clean_rom_title(filename);
						const float text_width =
								ImGui::GetContentRegionAvailWidth() - 20.0f;
						const std::string visible_name =
								fit_text_to_width(display_name, text_width);
						const std::string label = visible_name + "##" + filename;
						const bool selected = rom_loaded && filename == active_rom_name;
						ImGui::PushStyleColor(ImGuiCol_Header,
								ImVec4(0.078f, 0.722f, 0.651f, selected ? 0.30f : 0.12f));
						ImGui::PushStyleColor(ImGuiCol_HeaderHovered,
								ImVec4(0.078f, 0.722f, 0.651f, 0.24f));
						if (ImGui::Selectable(label.c_str(), selected, 0,
								ImVec2(0.0f, 38.0f)))
						{
							const std::string path =
									std::string(ROM_DIRECTORY) + "/" + filename;
							load_rom(path.c_str());
						}
						ImGui::PopStyleColor(2);
					}
				}
				ImGui::EndChild();

				ImGui::NextColumn();
				if (ImGui::BeginChild("controls-panel", ImVec2(0.0f, 0.0f), true))
				{
					ImGui::TextColored(ImVec4(0.90f, 0.92f, 0.96f, 1.0f),
							"Controls & Display");
					if (!status_message.empty())
						ImGui::TextWrapped("%s", status_message.c_str());

					const float button_width = ImGui::GetContentRegionAvailWidth();
					if (ImGui::Button("Resume Game",
							ImVec2(button_width, 40.0f)) && rom_loaded)
						overlay_open = false;
					if (ImGui::Button("Reset",
							ImVec2(button_width, 40.0f)) && rom_loaded)
					{
						gb_reset(&gb);
						reset_audio_apu();
						gb.hram_io[0x26] = 0;
						std::memset(lcd_pixels, 0, sizeof(lcd_pixels));
					}

					ImGui::Separator();
					ImGui::TextUnformatted("Color Palette");
					ImGui::PushItemWidth(ImGui::GetContentRegionAvailWidth());
					if (ImGui::Combo("##palette", &selected_palette,
							palette_names, PALETTE_COUNT))
						apply_palette_preset(selected_palette);
					ImGui::PopItemWidth();

					const ImVec2 swatch_min = ImGui::GetCursorScreenPos();
					const float swatch_width = ImGui::GetContentRegionAvailWidth();
					const float swatch_height = 24.0f;
					for (int shade = 0; shade < 4; shade++)
					{
						const float left = swatch_min.x +
								swatch_width * static_cast<float>(shade) / 4.0f;
						const float right = swatch_min.x +
								swatch_width * static_cast<float>(shade + 1) / 4.0f;
						ImGui::GetWindowDrawList()->AddRectFilled(
								ImVec2(left, swatch_min.y),
								ImVec2(right, swatch_min.y + swatch_height),
								palette_draw_color(shade));
					}
					ImGui::GetWindowDrawList()->AddRect(swatch_min,
							ImVec2(swatch_min.x + swatch_width,
									swatch_min.y + swatch_height),
							IM_COL32(42, 49, 64, 255));
					ImGui::Dummy(ImVec2(swatch_width, swatch_height + 4.0f));

					if (custom_palette_active)
						ImGui::TextDisabled("Custom palette adjustments active");
					if (ImGui::CollapsingHeader("Custom Colors"))
					{
						static const char *const shade_names[4] =
						{
							"Shade 0 - Lightest", "Shade 1 - Light",
							"Shade 2 - Dark", "Shade 3 - Darkest"
						};
						for (int shade = 0; shade < 4; shade++)
						{
							if (ImGui::ColorEdit3(shade_names[shade],
									palette_colors[shade]))
								custom_palette_active = true;
						}
					}

					ImGui::Separator();
					ImGui::TextUnformatted("3D Voxel Engine");
					ImGui::Checkbox("3D Voxel Mode", &voxel_3d_mode);
					ImGui::SliderFloat("Extrusion Depth", &voxel_depth_scale,
							0.2f, 3.5f, "%.1f");
					ImGui::SliderFloat("Camera Pitch", &cam_pitch,
							-60.0f, 60.0f, "%.0f deg");
					ImGui::SliderFloat("Camera Yaw", &cam_yaw,
							-60.0f, 60.0f, "%.0f deg");
					if (ImGui::Button("Reset Camera Angle",
							ImVec2(ImGui::GetContentRegionAvailWidth(), 40.0f)))
					{
						cam_pitch = -26.0f;
						cam_yaw = 20.0f;
					}
				}
				ImGui::EndChild();
				ImGui::Columns(1);
			}
			ImGui::EndChild();

			ImGui::Separator();
			ImGui::TextDisabled(
					"[D-Pad] Navigate    [X] Select    [O] Resume    [SELECT] Menu");
		}
		ImGui::EndChild();
	}
	ImGui::End();
	ImGui::PopStyleColor();
	ImGui::PopStyleVar();
}

void draw_console_dashboard(const SceCtrlData &pad)
{
	static int active_tab = 0;
	static bool previous_left = false;
	static bool previous_right = false;
	static bool previous_triangle = false;
	const bool left = (pad.buttons & SCE_CTRL_LTRIGGER) != 0;
	const bool right = (pad.buttons & SCE_CTRL_RTRIGGER) != 0;
	const bool triangle = (pad.buttons & SCE_CTRL_TRIANGLE) != 0;
	if (left && !previous_left)
		active_tab = (active_tab + 3) % 4;
	if (right && !previous_right)
		active_tab = (active_tab + 1) % 4;
	if (active_tab == 0 && triangle && !previous_triangle)
		scan_roms();
	previous_left = left;
	previous_right = right;
	previous_triangle = triangle;

	static const char *const tabs[] = {"LIBRARY", "VISUALS", "STATES", "AUDIO"};
	static const char *const backdrop_names[] =
			{"Pure Black Diorama", "3D Handheld"};
	static const char *const slots[] = {"Slot 1", "Slot 2", "Slot 3"};
	const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar
			| ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse
			| ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings
			| ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
	ImGui::SetNextWindowPos(ImVec2(0, 0), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(960, 544), ImGuiCond_Always);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
	ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
	if (ImGui::Begin("vita-gb-dashboard", NULL, flags))
	{
		ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(0, 0),
				ImVec2(960, 544), IM_COL32(10, 12, 18, 204));
		ImGui::SetCursorScreenPos(ImVec2(24, 16));
		if (ImGui::BeginChild("dashboard-header", ImVec2(912, 68), true))
		{
			ImGui::SetCursorPos(ImVec2(16, 20));
			ImGui::TextColored(ImVec4(0.40f, 0.95f, 0.84f, 1),
					"VITA-GB 3D");
			const std::string title = rom_loaded
					? fit_text_to_width(clean_rom_title(active_rom_name), 180)
					: "No Game Loaded";
			ImGui::SameLine(180);
			ImGui::TextColored(ImVec4(0.88f, 0.91f, 0.96f, 1),
					"%s", title.c_str());
			ImGui::SameLine(380);
			for (int i = 0; i < 4; i++)
			{
				if (i != 0)
					ImGui::SameLine(0, 6);
				if (ImGui::Button(tabs[i], ImVec2(112, 38)))
					active_tab = i;
			}
		}
		ImGui::EndChild();
		ImGui::SetCursorScreenPos(ImVec2(24, 96));
		if (ImGui::BeginChild("dashboard-card", ImVec2(912, 388), true))
		{
			ImGui::TextColored(ImVec4(0.40f, 0.95f, 0.84f, 1),
					"%s", tabs[active_tab]);
			ImGui::SameLine();
			ImGui::TextDisabled("L/R switches tabs");
			ImGui::Separator();

			if (active_tab == 0)
			{
				ImGui::TextDisabled(
						"Cross: Launch   Triangle: Refresh   %u ROMs",
						static_cast<unsigned int>(rom_files.size()));
				if (!status_message.empty())
					ImGui::TextWrapped("%s", status_message.c_str());
				if (ImGui::BeginChild("rom-browser",
						ImVec2(0, 286), true))
				{
					if (rom_files.empty())
						ImGui::TextDisabled("No .gb/.gbc files found in the library roots.");
					for (size_t i = 0; i < rom_files.size(); i++)
					{
						const std::string &path = rom_files[i];
						const std::string name = rom_basename(path);
						const std::string visible =
								fit_text_to_width(clean_rom_title(name),
										ImGui::GetContentRegionAvailWidth() - 24);
						const std::string label = visible + "##" + path;
						if (ImGui::Selectable(label.c_str(),
								rom_loaded && path == active_rom_path,
								0, ImVec2(0, 38)))
							load_rom(path.c_str());
					}
				}
				ImGui::EndChild();
				if (ImGui::Button("Refresh List [Triangle]"))
					scan_roms();
			}
			else if (active_tab == 1)
			{
				ImGui::Columns(2, "visual-columns", false);
				ImGui::SetColumnWidth(0, 440);
				ImGui::PushItemWidth(400);
				ImGui::Combo("Backdrop Mode", &backdrop_mode,
						backdrop_names, 2);
				if (ImGui::Combo("Color Palette", &selected_palette,
						palette_names, PALETTE_COUNT))
					apply_palette_preset(selected_palette);
				ImGui::SliderFloat("3D Depth Scale", &voxel_depth_scale,
						0.2f, 3.5f, "%.1f");
				ImGui::SliderFloat("Camera Zoom", &cam_zoom,
						-140.0f, 150.0f, "%.0f");
				ImGui::PopItemWidth();
				ImGui::NextColumn();
				ImGui::Indent(16);
				if (ImGui::Checkbox("Gyroscope Parallax",
						&gyro_parallax_enabled))
				{
					if (gyro_parallax_enabled && motion_sampling)
					{
						SceMotionState state = {};
						if (sceMotionGetState(&state) >= 0)
							motion_angles(state, &gyro_pitch_baseline,
									&gyro_yaw_baseline);
					}
					else
					{
						gyro_pitch_offset = 0.0f;
						gyro_yaw_offset = 0.0f;
					}
				}
				ImGui::Checkbox("Profiler HUD", &profiler_hud_enabled);
				ImGui::Checkbox("3D Voxel Mode", &voxel_3d_mode);
				ImGui::Unindent(16);
				ImGui::SliderFloat("Camera Pitch", &cam_pitch,
						-60, 60, "%.0f deg");
				ImGui::SliderFloat("Camera Yaw", &cam_yaw,
						-60, 60, "%.0f deg");
				if (ImGui::Button("Reset Camera",
						ImVec2(ImGui::GetContentRegionAvailWidth(), 38)))
				{
					cam_pitch = -26;
					cam_yaw = 20;
					cam_zoom = 0;
					gyro_yaw_offset = 0;
					gyro_pitch_offset = 0;
				}
				ImGui::Columns(1);
			}
			else if (active_tab == 2)
			{
				ImGui::PushItemWidth(220);
				ImGui::Combo("Save Slot", &selected_state_slot, slots, 3);
				ImGui::PopItemWidth();
				for (size_t slot = 0; slot < SAVE_SLOT_COUNT; slot++)
				{
					const std::string path = rom_loaded
							? save_state_path(active_rom_path, slot) : "";
					SceIoStat stat = {};
					const bool saved = rom_loaded
							&& sceIoGetstat(path.c_str(), &stat) >= 0;
					ImGui::Text("Slot %u", static_cast<unsigned int>(slot + 1));
					ImGui::SameLine(110);
					ImGui::TextColored(saved
							? ImVec4(0.36f, 0.92f, 0.62f, 1)
							: ImVec4(0.58f, 0.61f, 0.68f, 1),
							"%s", saved ? "[SAVED]" : "[EMPTY]");
				}
				if (ImGui::Button("Save State") && rom_loaded)
				{
					if (save_state_to_slot(
							static_cast<size_t>(selected_state_slot)))
						status_message = "State saved";
				}
				ImGui::SameLine();
				if (ImGui::Button("Load State") && rom_loaded)
					load_state_from_slot(static_cast<size_t>(selected_state_slot));
				if (ImGui::Button("Reset ROM") && rom_loaded)
				{
					gb_reset(&gb);
					reset_audio_apu();
					gb.hram_io[0x26] = 0;
					std::memset(lcd_pixels, 0, sizeof(lcd_pixels));
					reset_rewind_buffer();
				}
			}
			else
			{
				ImGui::PushItemWidth(420);
				ImGui::SliderFloat("Audio Volume", &audio_volume,
						0, 100, "%.0f%%");
				ImGui::SameLine();
				ImGui::Indent(16);
				ImGui::Checkbox("Mute", &audio_muted);
				ImGui::Unindent(16);
				ImGui::PopItemWidth();
				ImGui::Separator();
				ImGui::TextColored(ImVec4(0.40f, 0.95f, 0.84f, 1),
						"CONTROLS & HOTKEYS");
				ImGui::TextUnformatted("Hold L: Rewind");
				ImGui::TextUnformatted("Hold R: Fast-Forward 3x");
				ImGui::TextUnformatted("Right Stick: Orbit 3D");
				ImGui::TextUnformatted("Select + Right Stick: Zoom");
				ImGui::TextUnformatted("Select + Start: Menu");
			}
		}
		ImGui::EndChild();
		ImGui::SetCursorScreenPos(ImVec2(24, 496));
		if (ImGui::BeginChild("dashboard-footer", ImVec2(912, 32), true))
			ImGui::TextDisabled("[X] Select   [O] Resume   [L/R] Tabs   [Select+Start] Close");
		ImGui::EndChild();
	}
	ImGui::End();
	ImGui::PopStyleColor();
	ImGui::PopStyleVar();
}

void set_gameboy_buttons(const SceCtrlData &pad)
{
	gb.direct.joypad_bits.up = !(pad.buttons & SCE_CTRL_UP);
	gb.direct.joypad_bits.down = !(pad.buttons & SCE_CTRL_DOWN);
	gb.direct.joypad_bits.left = !(pad.buttons & SCE_CTRL_LEFT);
	gb.direct.joypad_bits.right = !(pad.buttons & SCE_CTRL_RIGHT);
	gb.direct.joypad_bits.a = !(pad.buttons & SCE_CTRL_CROSS);
	gb.direct.joypad_bits.b =
			!(pad.buttons & (SCE_CTRL_SQUARE | SCE_CTRL_CIRCLE));
	gb.direct.joypad_bits.start = !(pad.buttons & SCE_CTRL_START);
	const bool stick_moved =
			std::abs(static_cast<int>(pad.rx) - 128) > 16
			|| std::abs(static_cast<int>(pad.ry) - 128) > 16;
	gb.direct.joypad_bits.select = !((pad.buttons & SCE_CTRL_SELECT)
			&& !stick_moved);
}

float normalized_stick_axis(uint8_t value)
{
	const int offset = static_cast<int>(value) - 128;
	const int magnitude = std::abs(offset);
	if (magnitude <= 16)
		return 0.0f;
	const float scaled = static_cast<float>(magnitude - 16) / 111.0f;
	return offset < 0 ? -scaled : scaled;
}

void update_camera_from_stick(const SceCtrlData &pad)
{
	const float yaw_input = normalized_stick_axis(pad.rx);
	const float vertical_input = normalized_stick_axis(pad.ry);
	if (pad.buttons & SCE_CTRL_SELECT)
		cam_zoom = std::max(-140.0f, std::min(150.0f,
				cam_zoom - vertical_input * 0.8f));
	else
	{
		cam_yaw = std::max(-60.0f,
				std::min(60.0f, cam_yaw + yaw_input * 0.45f));
		cam_pitch = std::max(-60.0f, std::min(60.0f,
				cam_pitch - vertical_input * 0.45f));
	}
}

void motion_angles(const SceMotionState &state, float *pitch, float *yaw)
{
	const SceFQuaternion &q = state.deviceQuat;
	const float sin_pitch = std::max(-1.0f, std::min(1.0f,
			2.0f * (q.w * q.x - q.y * q.z)));
	*pitch = std::asin(sin_pitch) * 57.2957795f;
	*yaw = std::atan2(2.0f * (q.w * q.y + q.x * q.z),
			1.0f - 2.0f * (q.x * q.x + q.y * q.y)) * 57.2957795f;
}

void initialize_motion()
{
	const int start_result = sceMotionStartSampling();
	if (start_result < 0 && start_result != SCE_MOTION_ERROR_ALREADY_SAMPLING)
	{
		sceClibPrintf("sceMotionStartSampling failed: 0x%08X\n", start_result);
		return;
	}
	motion_sampling = true;
	const int bias_result = sceMotionSetGyroBiasCorrection(1);
	const int tilt_result = sceMotionSetTiltCorrection(1);
	if (bias_result < 0)
		sceClibPrintf("sceMotionSetGyroBiasCorrection failed: 0x%08X\n",
				bias_result);
	if (tilt_result < 0)
		sceClibPrintf("sceMotionSetTiltCorrection failed: 0x%08X\n",
				tilt_result);
	SceMotionState state = {};
	if (sceMotionGetState(&state) >= 0)
		motion_angles(state, &gyro_pitch_baseline, &gyro_yaw_baseline);
}

void update_motion_parallax()
{
	if (!gyro_parallax_enabled || !motion_sampling)
	{
		gyro_yaw_offset *= 0.88f;
		gyro_pitch_offset *= 0.88f;
		return;
	}
	SceMotionState state = {};
	if (sceMotionGetState(&state) < 0)
		return;
	float pitch = 0.0f;
	float yaw = 0.0f;
	motion_angles(state, &pitch, &yaw);
	float pitch_delta = pitch - gyro_pitch_baseline;
	float yaw_delta = yaw - gyro_yaw_baseline;
	if (pitch_delta > 180.0f)
		pitch_delta -= 360.0f;
	else if (pitch_delta < -180.0f)
		pitch_delta += 360.0f;
	if (yaw_delta > 180.0f)
		yaw_delta -= 360.0f;
	else if (yaw_delta < -180.0f)
		yaw_delta += 360.0f;
	const float target_pitch = std::max(-22.0f, std::min(22.0f,
			pitch_delta * 0.7f));
	const float target_yaw = std::max(-22.0f, std::min(22.0f,
			yaw_delta * 0.7f));
	gyro_pitch_offset += (target_pitch - gyro_pitch_offset) * 0.10f;
	gyro_yaw_offset += (target_yaw - gyro_yaw_offset) * 0.10f;
}

void draw_profiler_overlay()
{
	ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_Always);
	ImGui::SetNextWindowBgAlpha(0.65f);
	if (ImGui::Begin("vita-gb-profiler", NULL,
			ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
					| ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize
					| ImGuiWindowFlags_NoSavedSettings
					| ImGuiWindowFlags_NoFocusOnAppearing
					| ImGuiWindowFlags_NoNav))
		ImGui::Text("Mesh %.2f ms  Render submit %.2f ms  Vertices %u",
				mesh_time_ms, render_submit_ms,
				static_cast<unsigned int>(voxel_vertex_count));
	ImGui::End();
}

} // namespace

uint8_t audio_read(uint_fast32_t address)
{
	return audio_register_value(address);
}

void audio_write(uint_fast32_t address, uint8_t value)
{
	write_audio_register(address, value);
}

int main()
{
	if (!ensure_data_directories())
	{
		std::printf("%s\n", status_message.c_str());
		sceKernelExitProcess(1);
		return 1;
	}
	scan_roms();
	overlay_open = true;

	const int arm_clock_result = scePowerSetArmClockFrequency(444);
	const int bus_clock_result = scePowerSetBusClockFrequency(222);
	const int gpu_clock_result = scePowerSetGpuClockFrequency(222);
	const int xbar_clock_result = scePowerSetGpuXbarClockFrequency(166);
	if (arm_clock_result < 0 || bus_clock_result < 0 ||
			gpu_clock_result < 0 || xbar_clock_result < 0)
		sceClibPrintf("Could not set all requested Vita clock frequencies\n");

	vglInit(0x100000);
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glOrtho(0, 960, 544, 0, -1, 1);
	glMatrixMode(GL_MODELVIEW);
	glLoadIdentity();
	glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
	std::memset(tex_buf, 0, sizeof(tex_buf));

	glGenBuffers(3, dynamic_voxel_vbos);
	if (dynamic_voxel_vbos[0] == 0 || dynamic_voxel_vbos[1] == 0 ||
			dynamic_voxel_vbos[2] == 0 || !build_static_shell_vbo())
	{
		sceClibPrintf("Could not create voxel buffers\n");
		sceKernelExitProcess(1);
		return 1;
	}

	GLuint texture = 0;
	glGenTextures(1, &texture);
	glBindTexture(GL_TEXTURE_2D, texture);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 256, 0, GL_RGBA,
			GL_UNSIGNED_BYTE, NULL);
	glEnable(GL_TEXTURE_2D);

	ImGui::CreateContext();
	ImGuiIO &io = ImGui::GetIO();
	ImFontConfig font_config;
	font_config.SizePixels = 20.0f;
	font_config.PixelSnapH = true;
	io.Fonts->AddFontDefault(&font_config);
	io.FontGlobalScale = 1.0f;
	io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
	io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
	ImGui::StyleColorsDark();
	apply_handheld_theme();
	if (!ImGui_ImplVitaGL_Init())
	{
		std::printf("Could not initialize ImGui vitaGL backend\n");
		sceKernelExitProcess(1);
		return 1;
	}
	if (!ImGui_ImplVitaGL_CreateDeviceObjects() || io.Fonts->TexID == NULL)
	{
		sceClibPrintf("Could not create ImGui font texture\n");
		ImGui_ImplVitaGL_Shutdown();
		ImGui::DestroyContext();
		sceKernelExitProcess(1);
		return 1;
	}
	const GLuint font_texture = static_cast<GLuint>(
			reinterpret_cast<intptr_t>(io.Fonts->TexID));
	glBindTexture(GL_TEXTURE_2D, font_texture);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glBindTexture(GL_TEXTURE_2D, 0);
	ImGui_ImplVitaGL_UseCustomShader(false);
	ImGui_ImplVitaGL_TouchUsage(true);
	ImGui_ImplVitaGL_UseIndirectFrontTouch(false);
	ImGui_ImplVitaGL_UseRearTouch(true);
	ImGui_ImplVitaGL_GamepadUsage(true);

	SceCtrlData pad = {};
	sceCtrlSetSamplingMode(SCE_CTRL_MODE_ANALOG_WIDE);
	initialize_motion();
	initialize_audio_output();
	const float x0 = 240.0f;
	const float y0 = 56.0f;
	const float x1 = 720.0f;
	const float y1 = 488.0f;
	const float u1 = static_cast<float>(LCD_WIDTH) / 256.0f;
	const float v1 = static_cast<float>(LCD_HEIGHT) / 256.0f;
	unsigned int frame_number = 0;
	bool imgui_diagnostics_printed = false;

	for (;;)
	{
		// The ImGui backend leaves scissor testing enabled after rendering.
		glDisable(GL_SCISSOR_TEST);
		glDepthMask(GL_TRUE);
		if (backdrop_mode == 0)
			glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
		else
			glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		sceCtrlPeekBufferPositive(0, &pad, 1);
		const bool pause_combo =
				(pad.buttons & (SCE_CTRL_SELECT | SCE_CTRL_START))
				== (SCE_CTRL_SELECT | SCE_CTRL_START);
		const bool overlay_toggled = pause_combo && !previous_pause_combo;
		previous_pause_combo = pause_combo;
		if (overlay_toggled)
		{
			overlay_open = !overlay_open;
			if (!rom_loaded)
				overlay_open = true;
		}
		const bool circle_pressed = (pad.buttons & SCE_CTRL_CIRCLE) != 0;
		const bool resume_toggled = circle_pressed && !previous_circle_pressed;
		previous_circle_pressed = circle_pressed;
		if (overlay_open && resume_toggled && rom_loaded)
			overlay_open = false;

		if ((pad.buttons & (SCE_CTRL_LTRIGGER | SCE_CTRL_RTRIGGER |
				SCE_CTRL_START)) == (SCE_CTRL_LTRIGGER | SCE_CTRL_RTRIGGER |
				SCE_CTRL_START))
			break;

		update_motion_parallax();
		if (!overlay_open && voxel_3d_mode)
			update_camera_from_stick(pad);

		const bool gameplay_active = rom_loaded && !overlay_open
				&& !overlay_toggled && !resume_toggled;
		rewind_active = gameplay_active
				&& (pad.buttons & SCE_CTRL_LTRIGGER) != 0;
		if (rewind_active)
		{
			gb.direct.joypad = 0xFF;
			if (++rewind_playback_counter >= 7)
			{
				rewind_playback_counter = 0;
				pop_rewind_snapshot();
			}
		}
		else if (gameplay_active)
		{
			rewind_playback_counter = 0;
			const unsigned int steps = (pad.buttons & SCE_CTRL_RTRIGGER) ? 3 : 1;
			for (unsigned int step = 0; step < steps; step++)
			{
				set_gameboy_buttons(pad);
				gb_run_frame(&gb);
				generate_audio_frame(steps > 1);
				frame_counter++;
				if (++rewind_capture_counter >= 20)
				{
					rewind_capture_counter = 0;
					capture_rewind_snapshot();
				}
			}
		}
		else
		{
			gb.direct.joypad = 0xFF;
			rewind_playback_counter = 0;
		}

		const uint64_t mesh_started = sceKernelGetProcessTimeWide();
		if (rom_loaded && voxel_3d_mode)
		{
			build_voxel_mesh();
			mesh_time_ms = (sceKernelGetProcessTimeWide() - mesh_started) / 1000.0;
		}
		else
		{
			mesh_time_ms = 0.0;
			voxel_vertex_count = 0;
		}
		const uint64_t gpu_started = sceKernelGetProcessTimeWide();
		if (rom_loaded && voxel_3d_mode)
		{
			draw_voxel_frame();
		}
		else if (rom_loaded)
		{
			glUseProgram(0);
			glDisable(GL_DEPTH_TEST);
			glDisable(GL_CULL_FACE);
			glDisable(GL_BLEND);
			glEnable(GL_TEXTURE_2D);
			glMatrixMode(GL_PROJECTION);
			glLoadIdentity();
			glOrtho(0, 960, 544, 0, -1, 1);
			glMatrixMode(GL_MODELVIEW);
			glLoadIdentity();

			update_texture_palette();
			glBindTexture(GL_TEXTURE_2D, texture);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RGBA,
					GL_UNSIGNED_BYTE, tex_buf);
			glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
			glBegin(GL_QUADS);
				glTexCoord2f(0.0f, 0.0f); glVertex3f(x0, y0, 0);
				glTexCoord2f(u1, 0.0f); glVertex3f(x1, y0, 0);
				glTexCoord2f(u1, v1); glVertex3f(x1, y1, 0);
				glTexCoord2f(0.0f, v1); glVertex3f(x0, y1, 0);
			glEnd();
		}
		render_submit_ms =
				(sceKernelGetProcessTimeWide() - gpu_started) / 1000.0;

		ImGui_ImplVitaGL_NewFrame();
		if (overlay_open)
			draw_console_dashboard(pad);
		else if (profiler_hud_enabled)
			draw_profiler_overlay();
		if (rewind_active)
		{
			ImGui::SetNextWindowPos(ImVec2(20, 20), ImGuiCond_Always);
			ImGui::SetNextWindowBgAlpha(0.70f);
			if (ImGui::Begin("rewind-indicator", NULL,
					ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
							| ImGuiWindowFlags_NoMove
							| ImGuiWindowFlags_AlwaysAutoResize
							| ImGuiWindowFlags_NoSavedSettings
							| ImGuiWindowFlags_NoNav))
				ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.55f, 1.0f),
						"REWIND <<");
			ImGui::End();
		}
		glUseProgram(0);
		glDisable(GL_DEPTH_TEST);
		glDisable(GL_CULL_FACE);
		glDisable(GL_LIGHTING);
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		glEnable(GL_TEXTURE_2D);
		glViewport(0, 0, 960, 544);
		glBindBuffer(GL_ARRAY_BUFFER, 0);
		glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
		glBindTexture(GL_TEXTURE_2D, 0);
		glColor4f(1, 1, 1, 1);
		glMatrixMode(GL_PROJECTION);
		glLoadIdentity();
		glOrtho(0, 960, 544, 0, -1, 1);
		glMatrixMode(GL_MODELVIEW);
		glLoadIdentity();
		ImGui::Render();
		ImDrawData *draw_data = ImGui::GetDrawData();
		if (!imgui_diagnostics_printed)
		{
			sceClibPrintf("ImGui VtxCount: %d, TexID: %p\n",
					draw_data->TotalVtxCount, io.Fonts->TexID);
			imgui_diagnostics_printed = true;
		}
		ImGui_ImplVitaGL_RenderDrawData(draw_data);
		vglSwapBuffers(GL_FALSE);
		if (frame_number++ == 0)
			sceClibPrintf("First frame rendered\n");
	}

	if (!save_battery_ram())
		sceClibPrintf("Battery save failed on exit: %s\n", status_message.c_str());
	if (motion_sampling)
		sceMotionStopSampling();
	shutdown_audio_output();
	ImGui_ImplVitaGL_Shutdown();
	ImGui::DestroyContext();
	glDeleteBuffers(3, dynamic_voxel_vbos);
	if (static_shell_vbo != 0)
		glDeleteBuffers(1, &static_shell_vbo);
	if (texture != 0)
		glDeleteTextures(1, &texture);
	std::free(priv.rom);
	std::free(priv.cart_ram);
	sceKernelExitProcess(0);
	return 0;
}
