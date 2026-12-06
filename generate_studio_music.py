import numpy as np
import scipy.io.wavfile as wavfile
import subprocess
from pathlib import Path

SR = 44100

def envelope(n_samples, attack=0.01, decay=0.05, sustain=0.7, release=0.1):
    n_att = int(attack * SR)
    n_dec = int(decay * SR)
    n_rel = int(release * SR)
    n_sus = max(0, n_samples - n_att - n_dec - n_rel)
    env = np.zeros(n_samples)
    idx = 0
    if n_att > 0:
        env[idx:idx+n_att] = np.linspace(0, 1, n_att)
        idx += n_att
    if n_dec > 0:
        env[idx:idx+n_dec] = np.linspace(1, sustain, n_dec)
        idx += n_dec
    if n_sus > 0:
        env[idx:idx+n_sus] = sustain
        idx += n_sus
    if n_rel > 0:
        actual_rel = min(n_rel, n_samples - idx)
        env[idx:idx+actual_rel] = np.linspace(sustain, 0, actual_rel)
    return env[:n_samples]

def pluck(freq, duration, pan=0.0):
    n = int(duration * SR)
    t = np.linspace(0, duration, n, False)
    # Fundamental + harmonics with quick exponential decay
    harmonics = [1.0, 0.5, 0.25, 0.12, 0.06]
    sig = np.zeros(n)
    for h_idx, h_amp in enumerate(harmonics, start=1):
        decay_factor = 4.0 + h_idx * 3.0
        sig += h_amp * np.sin(2 * np.pi * freq * h_idx * t) * np.exp(-decay_factor * t)
    env = envelope(n, attack=0.005, decay=0.08, sustain=0.3, release=0.05)
    sig = sig * env
    left = sig * (1.0 - pan) * 0.5
    right = sig * (1.0 + pan) * 0.5
    return left, right

def flute_or_violin(freq, duration, pan=0.0, vibrato_rate=5.5, vibrato_depth=0.015):
    n = int(duration * SR)
    t = np.linspace(0, duration, n, False)
    vib = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
    phase = 2 * np.pi * freq * np.cumsum(vib) / SR
    sig = np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase) + 0.05 * np.sin(4 * phase)
    env = envelope(n, attack=0.08, decay=0.1, sustain=0.8, release=0.15)
    sig = sig * env
    left = sig * (1.0 - pan) * 0.5
    right = sig * (1.0 + pan) * 0.5
    return left, right

def warm_pad(freq, duration, pan=0.0):
    n = int(duration * SR)
    t = np.linspace(0, duration, n, False)
    # Detuned oscillators for rich stereo pad
    left_sig = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * (freq * 1.003) * t) + 0.25 * np.sin(2 * np.pi * (freq * 2.0) * t)
    right_sig = np.sin(2 * np.pi * (freq * 0.997) * t) + 0.5 * np.sin(2 * np.pi * (freq * 1.002) * t) + 0.25 * np.sin(2 * np.pi * (freq * 2.001) * t)
    env = envelope(n, attack=0.4, decay=0.2, sustain=0.75, release=0.5)
    return left_sig * env * (1.0 - pan) * 0.4, right_sig * env * (1.0 + pan) * 0.4

def warm_bass(freq, duration, pan=0.0):
    n = int(duration * SR)
    t = np.linspace(0, duration, n, False)
    sig = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-3.0 * t)
    env = envelope(n, attack=0.02, decay=0.1, sustain=0.7, release=0.1)
    sig = sig * env
    return sig * (1.0 - pan) * 0.5, sig * (1.0 + pan) * 0.5

def percussion_hit(kind="shaker", duration=0.15, pan=0.0):
    n = int(duration * SR)
    t = np.linspace(0, duration, n, False)
    if kind == "kick":
        freq = 80.0 * np.exp(-18.0 * t)
        sig = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-8.0 * t)
    elif kind == "snare":
        noise = (np.random.rand(n) * 2.0 - 1.0) * np.exp(-15.0 * t)
        tone = np.sin(2 * np.pi * 180.0 * t) * np.exp(-18.0 * t)
        sig = 0.7 * noise + 0.3 * tone
    else: # shaker / brush
        sig = (np.random.rand(n) * 2.0 - 1.0) * np.exp(-25.0 * t)
    left = sig * (1.0 - pan) * 0.5
    right = sig * (1.0 + pan) * 0.5
    return left, right

def note_freq(midi_note):
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

def build_pixar_wonder(total_dur=24.0):
    total_samples = int(total_dur * SR)
    left = np.zeros(total_samples)
    right = np.zeros(total_samples)
    
    bpm = 112.0
    beat_dur = 60.0 / bpm
    chords = [
        # G major, D major, E minor, C major (4 bars, repeated)
        {"root": 43, "notes": [55, 59, 62], "bass": 43}, # G
        {"root": 50, "notes": [57, 62, 66], "bass": 50}, # D
        {"root": 40, "notes": [52, 55, 59], "bass": 40}, # Em
        {"root": 48, "notes": [52, 55, 60], "bass": 48}, # C
    ]
    
    bar_dur = beat_dur * 4.0
    num_bars = int(total_dur / bar_dur)
    
    for bar in range(num_bars):
        chord = chords[bar % len(chords)]
        bar_start = bar * bar_dur
        
        # Bass note
        b_l, b_r = warm_bass(note_freq(chord["bass"]), bar_dur * 0.95, pan=-0.1)
        s_idx = int(bar_start * SR)
        e_idx = min(total_samples, s_idx + len(b_l))
        left[s_idx:e_idx] += b_l[:e_idx-s_idx] * 0.5
        right[s_idx:e_idx] += b_r[:e_idx-s_idx] * 0.5
        
        # Marimba Arpeggio (16th notes)
        arp_notes = chord["notes"] + [chord["notes"][1] + 12, chord["notes"][0] + 12]
        step_dur = beat_dur / 4.0
        for s in range(16):
            t_hit = bar_start + s * step_dur
            note_m = arp_notes[s % len(arp_notes)]
            pan_val = ((s % 4) - 1.5) * 0.4
            p_l, p_r = pluck(note_freq(note_m), step_dur * 2.5, pan=pan_val)
            s_idx = int(t_hit * SR)
            e_idx = min(total_samples, s_idx + len(p_l))
            left[s_idx:e_idx] += p_l[:e_idx-s_idx] * 0.35
            right[s_idx:e_idx] += p_r[:e_idx-s_idx] * 0.35
            
        # Percussion (Kick on 1 & 3, Snare on 2 & 4, Shaker on 8ths)
        for beat in range(4):
            t_beat = bar_start + beat * beat_dur
            if beat in [0, 2]:
                k_l, k_r = percussion_hit("kick", 0.25, pan=0.0)
                s_idx = int(t_beat * SR)
                e_idx = min(total_samples, s_idx + len(k_l))
                left[s_idx:e_idx] += k_l[:e_idx-s_idx] * 0.4
                right[s_idx:e_idx] += k_r[:e_idx-s_idx] * 0.4
            if beat in [1, 3]:
                sn_l, sn_r = percussion_hit("snare", 0.2, pan=0.1)
                s_idx = int(t_beat * SR)
                e_idx = min(total_samples, s_idx + len(sn_l))
                left[s_idx:e_idx] += sn_l[:e_idx-s_idx] * 0.3
                right[s_idx:e_idx] += sn_r[:e_idx-s_idx] * 0.3
            # Shaker on offbeat
            sh_l, sh_r = percussion_hit("shaker", 0.1, pan=-0.3)
            s_idx = int((t_beat + beat_dur * 0.5) * SR)
            e_idx = min(total_samples, s_idx + len(sh_l))
            left[s_idx:e_idx] += sh_l[:e_idx-s_idx] * 0.2
            right[s_idx:e_idx] += sh_r[:e_idx-s_idx] * 0.2
            
        # Flute / Strings soaring playful melody (every 2 bars)
        melody_notes = [67, 71, 74, 76, 74, 71, 69, 71] if bar % 2 == 0 else [76, 74, 72, 71, 69, 67, 69, 67]
        for m_idx, m_note in enumerate(melody_notes):
            t_m = bar_start + m_idx * (beat_dur * 0.5)
            f_l, f_r = flute_or_violin(note_freq(m_note), beat_dur * 0.7, pan=0.25)
            s_idx = int(t_m * SR)
            e_idx = min(total_samples, s_idx + len(f_l))
            left[s_idx:e_idx] += f_l[:e_idx-s_idx] * 0.45
            right[s_idx:e_idx] += f_r[:e_idx-s_idx] * 0.45

    # Normalize to -1.5 dBFS
    max_peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    target = 0.84 / max_peak
    return left * target, right * target

def build_adventure_acoustic(total_dur=24.0):
    total_samples = int(total_dur * SR)
    left = np.zeros(total_samples)
    right = np.zeros(total_samples)
    bpm = 120.0
    beat_dur = 60.0 / bpm
    chords = [
        {"root": 48, "notes": [60, 64, 67], "bass": 36}, # C
        {"root": 45, "notes": [57, 60, 64], "bass": 45}, # Am
        {"root": 41, "notes": [53, 57, 60], "bass": 41}, # F
        {"root": 43, "notes": [55, 59, 62], "bass": 43}, # G
    ]
    bar_dur = beat_dur * 4.0
    num_bars = int(total_dur / bar_dur)
    for bar in range(num_bars):
        chord = chords[bar % len(chords)]
        bar_start = bar * bar_dur
        # Acoustic bass
        b_l, b_r = warm_bass(note_freq(chord["bass"]), bar_dur * 0.85, pan=0.0)
        s_idx = int(bar_start * SR)
        e_idx = min(total_samples, s_idx + len(b_l))
        left[s_idx:e_idx] += b_l[:e_idx-s_idx] * 0.5
        right[s_idx:e_idx] += b_r[:e_idx-s_idx] * 0.5
        # Fingerpicking guitar pattern
        pick_pattern = [chord["bass"] + 12, chord["notes"][0], chord["notes"][1], chord["notes"][2],
                        chord["notes"][1], chord["notes"][0], chord["notes"][2], chord["notes"][1]]
        step_dur = beat_dur * 0.5
        for s, p_note in enumerate(pick_pattern):
            t_hit = bar_start + s * step_dur
            pan_val = -0.4 if s % 2 == 0 else 0.4
            p_l, p_r = pluck(note_freq(p_note), step_dur * 1.8, pan=pan_val)
            s_idx = int(t_hit * SR)
            e_idx = min(total_samples, s_idx + len(p_l))
            left[s_idx:e_idx] += p_l[:e_idx-s_idx] * 0.4
            right[s_idx:e_idx] += p_r[:e_idx-s_idx] * 0.4
        # Stomp-clap percussion
        for beat in range(4):
            t_beat = bar_start + beat * beat_dur
            if beat in [0, 2]:
                k_l, k_r = percussion_hit("kick", 0.22, pan=-0.05)
                s_idx = int(t_beat * SR)
                e_idx = min(total_samples, s_idx + len(k_l))
                left[s_idx:e_idx] += k_l[:e_idx-s_idx] * 0.35
                right[s_idx:e_idx] += k_r[:e_idx-s_idx] * 0.35
            if beat in [1, 3]:
                sn_l, sn_r = percussion_hit("snare", 0.18, pan=0.15)
                s_idx = int(t_beat * SR)
                e_idx = min(total_samples, s_idx + len(sn_l))
                left[s_idx:e_idx] += sn_l[:e_idx-s_idx] * 0.3
                right[s_idx:e_idx] += sn_r[:e_idx-s_idx] * 0.3
        # Brass / Lead flourish
        if bar % 2 == 1:
            lead_notes = [72, 74, 76, 79, 76, 72]
            for l_idx, l_note in enumerate(lead_notes):
                t_lead = bar_start + l_idx * (beat_dur * 0.6)
                fl_l, fl_r = flute_or_violin(note_freq(l_note), beat_dur * 0.8, pan=0.3)
                s_idx = int(t_lead * SR)
                e_idx = min(total_samples, s_idx + len(fl_l))
                left[s_idx:e_idx] += fl_l[:e_idx-s_idx] * 0.35
                right[s_idx:e_idx] += fl_r[:e_idx-s_idx] * 0.35
    max_peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    target = 0.84 / max_peak
    return left * target, right * target

def build_fantasy_magic(total_dur=24.0):
    total_samples = int(total_dur * SR)
    left = np.zeros(total_samples)
    right = np.zeros(total_samples)
    bpm = 96.0
    beat_dur = 60.0 / bpm
    chords = [
        {"root": 53, "notes": [65, 69, 72], "bass": 41}, # F
        {"root": 50, "notes": [62, 65, 69], "bass": 38}, # Dm
        {"root": 46, "notes": [58, 62, 65], "bass": 46}, # Bb
        {"root": 48, "notes": [60, 64, 67], "bass": 48}, # C
    ]
    bar_dur = beat_dur * 4.0
    num_bars = int(total_dur / bar_dur)
    for bar in range(num_bars):
        chord = chords[bar % len(chords)]
        bar_start = bar * bar_dur
        # Ethereal pad swell
        for n_chord in chord["notes"]:
            p_l, p_r = warm_pad(note_freq(n_chord), bar_dur, pan=0.0)
            s_idx = int(bar_start * SR)
            e_idx = min(total_samples, s_idx + len(p_l))
            left[s_idx:e_idx] += p_l[:e_idx-s_idx] * 0.35
            right[s_idx:e_idx] += p_r[:e_idx-s_idx] * 0.35
        # Soft bass
        b_l, b_r = warm_bass(note_freq(chord["bass"]), bar_dur * 0.9, pan=0.0)
        s_idx = int(bar_start * SR)
        e_idx = min(total_samples, s_idx + len(b_l))
        left[s_idx:e_idx] += b_l[:e_idx-s_idx] * 0.4
        right[s_idx:e_idx] += b_r[:e_idx-s_idx] * 0.4
        # Harp glissando arpeggio
        harp_notes = [chord["notes"][0], chord["notes"][1], chord["notes"][2], chord["notes"][0]+12,
                      chord["notes"][1]+12, chord["notes"][2]+12, chord["notes"][1]+12, chord["notes"][0]+12]
        step_dur = beat_dur * 0.5
        for h_step, h_note in enumerate(harp_notes):
            t_hit = bar_start + h_step * step_dur
            pan_val = ((h_step / len(harp_notes)) * 2.0 - 1.0) * 0.6 # Sweeping stereo harp
            hl, hr = pluck(note_freq(h_note), step_dur * 2.5, pan=pan_val)
            s_idx = int(t_hit * SR)
            e_idx = min(total_samples, s_idx + len(hl))
            left[s_idx:e_idx] += hl[:e_idx-s_idx] * 0.35
            right[s_idx:e_idx] += hr[:e_idx-s_idx] * 0.35
    max_peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    target = 0.82 / max_peak
    return left * target, right * target

def build_calm_storybook(total_dur=24.0):
    total_samples = int(total_dur * SR)
    left = np.zeros(total_samples)
    right = np.zeros(total_samples)
    bpm = 84.0
    beat_dur = 60.0 / bpm
    chords = [
        {"root": 51, "notes": [63, 67, 70], "bass": 39}, # Eb
        {"root": 48, "notes": [60, 63, 67], "bass": 36}, # Cm
        {"root": 44, "notes": [56, 60, 63], "bass": 44}, # Ab
        {"root": 46, "notes": [58, 62, 65], "bass": 46}, # Bb
    ]
    bar_dur = beat_dur * 4.0
    num_bars = int(total_dur / bar_dur)
    for bar in range(num_bars):
        chord = chords[bar % len(chords)]
        bar_start = bar * bar_dur
        # Legato strings
        for n_chord in chord["notes"]:
            p_l, p_r = warm_pad(note_freq(n_chord), bar_dur, pan=-0.2)
            s_idx = int(bar_start * SR)
            e_idx = min(total_samples, s_idx + len(p_l))
            left[s_idx:e_idx] += p_l[:e_idx-s_idx] * 0.3
            right[s_idx:e_idx] += p_r[:e_idx-s_idx] * 0.3
        # Warm sub bass
        b_l, b_r = warm_bass(note_freq(chord["bass"]), bar_dur * 0.95, pan=0.0)
        s_idx = int(bar_start * SR)
        e_idx = min(total_samples, s_idx + len(b_l))
        left[s_idx:e_idx] += b_l[:e_idx-s_idx] * 0.35
        right[s_idx:e_idx] += b_r[:e_idx-s_idx] * 0.35
        # Music box / Celesta melody
        celesta_notes = [chord["notes"][1] + 12, chord["notes"][2] + 12, chord["notes"][0] + 12, chord["notes"][1] + 12]
        step_dur = beat_dur
        for c_idx, c_note in enumerate(celesta_notes):
            t_hit = bar_start + c_idx * step_dur
            cl, cr = pluck(note_freq(c_note), step_dur * 2.0, pan=0.25)
            s_idx = int(t_hit * SR)
            e_idx = min(total_samples, s_idx + len(cl))
            left[s_idx:e_idx] += cl[:e_idx-s_idx] * 0.4
            right[s_idx:e_idx] += cr[:e_idx-s_idx] * 0.4
    max_peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    target = 0.82 / max_peak
    return left * target, right * target

def save_track(name, left, right, out_dirs):
    stereo = np.vstack([left, right]).T
    stereo_int16 = (stereo * 32767).astype(np.int16)
    temp_wav = Path("temp_music.wav")
    wavfile.write(temp_wav, SR, stereo_int16)
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Save WAV
        wav_dest = out_dir / f"{name}.wav"
        wavfile.write(wav_dest, SR, stereo_int16)
        # Convert to MP3
        mp3_dest = out_dir / f"{name}.mp3"
        cmd = ["ffmpeg", "-y", "-i", str(temp_wav), "-b:a", "192k", str(mp3_dest)]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print(f"Generated {name} in {out_dir}")
    if temp_wav.exists():
        temp_wav.unlink()

def main():
    backend_dir = Path("backend/storage/music")
    frontend_dir = Path("frontend/public/audio/music")
    out_dirs = [backend_dir, frontend_dir]
    
    tracks = [
        ("pixar_wonder", build_pixar_wonder),
        ("adventure_acoustic", build_adventure_acoustic),
        ("fantasy_magic", build_fantasy_magic),
        ("calm_storybook", build_calm_storybook),
        ("playful_adventure", build_pixar_wonder), # Upgrade legacy name
        ("whimsical_fantasy", build_fantasy_magic), # Upgrade legacy name
        ("cyberpunk_pulse", build_adventure_acoustic), # Upgrade legacy name
    ]
    
    for name, builder in tracks:
        print(f"Building {name}...")
        l, r = builder(total_dur=24.0)
        save_track(name, l, r, out_dirs)

if __name__ == "__main__":
    main()
