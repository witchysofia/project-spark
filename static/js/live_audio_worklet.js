/* AudioWorklet processors for Gemini Live (16 kHz capture + 24 kHz ring-buffer playback). */

class LiveCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.muted = false;
    this.silenceGateEnabled = opts.silenceGate !== false;
    this.pttEnabled = false;
    this.pttActive = false;
    this.rmsThreshold = 0.012;
    this.hangoverFrames = Math.ceil((0.55 * sampleRate) / 128);
    this.hangoverCounter = 0;
    this.gateOpen = false;
    this._acc = [];
    this._chunkSamples = 1600; // 100ms @ 16kHz
    this._meterCounter = 0;

    this.port.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "config") {
        if (typeof msg.muted === "boolean") this.muted = msg.muted;
        if (typeof msg.silenceGate === "boolean") this.silenceGateEnabled = msg.silenceGate;
        if (typeof msg.pttEnabled === "boolean") this.pttEnabled = msg.pttEnabled;
        if (typeof msg.pttActive === "boolean") this.pttActive = msg.pttActive;
        if (this.muted || (this.pttEnabled && !this.pttActive)) {
          if (this.gateOpen) {
            this.gateOpen = false;
            this.hangoverCounter = 0;
            this._flushPcm();
            this.port.postMessage({ type: "audio_stream_end" });
          }
        }
      }
    };
  }

  _flushPcm() {
    if (this._acc.length === 0) return;
    const pcm = new Int16Array(this._acc.length);
    for (let i = 0; i < this._acc.length; i++) {
      const s = Math.max(-1, Math.min(1, this._acc[i]));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    this._acc.length = 0;
    this.port.postMessage({ type: "pcm", buffer: pcm.buffer }, [pcm.buffer]);
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input || input.length === 0) return true;

    let sumSq = 0;
    for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
    const rms = Math.sqrt(sumSq / input.length);

    this._meterCounter++;
    if (this._meterCounter >= 4) {
      this._meterCounter = 0;
      this.port.postMessage({ type: "mic_rms", rms: this.muted ? 0 : rms });
    }

    const allowedByControls = !this.muted && (!this.pttEnabled || this.pttActive);
    if (!allowedByControls) {
      return true;
    }

    let shouldSend = true;
    if (this.silenceGateEnabled && !this.pttEnabled) {
      if (rms >= this.rmsThreshold) {
        this.gateOpen = true;
        this.hangoverCounter = this.hangoverFrames;
      } else if (this.hangoverCounter > 0) {
        this.hangoverCounter--;
      } else if (this.gateOpen) {
        this.gateOpen = false;
        this._flushPcm();
        this.port.postMessage({ type: "audio_stream_end" });
      }
      shouldSend = this.gateOpen;
    } else {
      this.gateOpen = true;
    }

    if (!shouldSend) return true;

    // Simple linear downsampling from AudioContext sampleRate -> 16 kHz
    const outLen = Math.floor(input.length / this.ratio);
    for (let i = 0; i < outLen; i++) {
      const pos = i * this.ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = input[idx] || 0;
      const b = input[Math.min(idx + 1, input.length - 1)] || a;
      this._acc.push(a + (b - a) * frac);
    }

    if (this._acc.length >= this._chunkSamples) {
      this._flushPcm();
    }
    return true;
  }
}

class LivePlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.srcRate = 24000;
    this.ratio = this.srcRate / sampleRate;
    // Ring buffer holding up to 10 seconds of 24 kHz float samples
    this.capacity = 24000 * 10;
    this.ring = new Float32Array(this.capacity);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.available = 0;
    this.fracPos = 0;
    this.wasPlaying = false;
    this._rmsCounter = 0;

    this.port.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "clear") {
        this.readIdx = 0;
        this.writeIdx = 0;
        this.available = 0;
        this.fracPos = 0;
        if (this.wasPlaying) {
          this.wasPlaying = false;
          this.port.postMessage({ type: "playback_rms", rms: 0, playing: false });
          this.port.postMessage({ type: "playback_drained" });
        }
        return;
      }
      if (msg.type === "pcm" && msg.buffer) {
        const i16 = new Int16Array(msg.buffer);
        for (let i = 0; i < i16.length; i++) {
          if (this.available >= this.capacity) {
            this.readIdx = (this.readIdx + 1) % this.capacity;
            this.available--;
          }
          this.ring[this.writeIdx] = i16[i] / 32768.0;
          this.writeIdx = (this.writeIdx + 1) % this.capacity;
          this.available++;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0] && outputs[0][0];
    if (!out) return true;

    let sumSq = 0;
    let produced = false;

    for (let i = 0; i < out.length; i++) {
      if (this.available >= 2) {
        const s0 = this.ring[this.readIdx];
        const s1 = this.ring[(this.readIdx + 1) % this.capacity];
        const sample = s0 + (s1 - s0) * this.fracPos;
        out[i] = sample;
        sumSq += sample * sample;
        produced = true;

        this.fracPos += this.ratio;
        const step = Math.floor(this.fracPos);
        if (step > 0) {
          this.fracPos -= step;
          const adv = Math.min(step, this.available);
          this.readIdx = (this.readIdx + adv) % this.capacity;
          this.available -= adv;
        }
      } else {
        out[i] = 0;
      }
    }

    const rms = produced ? Math.sqrt(sumSq / out.length) : 0;
    this._rmsCounter++;
    if (this._rmsCounter >= 12) {
      // ~32ms ticks @ 48kHz -> drives reactive 2-frame talking animation
      this._rmsCounter = 0;
      this.port.postMessage({ type: "playback_rms", rms, playing: produced });
    }

    if (produced) {
      this.wasPlaying = true;
    } else if (this.wasPlaying && this.available < 2) {
      this.wasPlaying = false;
      this.port.postMessage({ type: "playback_rms", rms: 0, playing: false });
      this.port.postMessage({ type: "playback_drained" });
    }
    return true;
  }
}

registerProcessor("live-capture-processor", LiveCaptureProcessor);
registerProcessor("live-playback-processor", LivePlaybackProcessor);
