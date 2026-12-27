(() => {
  class LiquidTopology extends HTMLElement {
    // 组件挂载时创建画布，根据页面状态和系统动效偏好绘制背景。
    connectedCallback() {
      const canvas = document.createElement('canvas');
      this.append(canvas);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const haze = document.createElement('canvas');
      const blur = haze.getContext('2d');
      const motion = matchMedia('(prefers-reduced-motion: reduce)');
      const animate = !document.body.classList.contains('graph-page');
      let visible = true;
      let last = 0;
      let frame;
      let phase = 0;
      const render = now => {
        if (!last || now - last >= 40) {
          phase += last ? Math.min(now - last, 80) * .00032 : 0;
          last = now;
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          this.paint(ctx, phase);
          blur.clearRect(0, 0, haze.width, haze.height);
          blur.drawImage(canvas, 0, 0, haze.width, haze.height);
          ctx.save();
          for (const radius of [5, 28]) {
            ctx.filter = 'blur(' + radius + 'px)';
            ctx.drawImage(haze, 0, 0, canvas.width, canvas.height);
          }
          ctx.restore();
        }
        if (animate && visible && !motion.matches && !document.hidden) frame = requestAnimationFrame(render);
      };
      const restart = () => {
        cancelAnimationFrame(frame);
        last = 0;
        if (visible && !document.hidden) render(performance.now());
      };
      const resize = new ResizeObserver(() => {
        const ratio = Math.min(devicePixelRatio, 1.6, 2200 / this.clientWidth);
        canvas.width = this.clientWidth * ratio;
        canvas.height = this.clientHeight * ratio;
        haze.width = canvas.width / 5;
        haze.height = canvas.height / 5;
        ctx.globalCompositeOperation = 'lighter';
        restart();
      });
      const observer = new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        restart();
      });
      resize.observe(this);
      observer.observe(this);
      motion.addEventListener('change', restart);
      document.addEventListener('visibilitychange', restart);
      this.dispose = () => {
        cancelAnimationFrame(frame);
        resize.disconnect();
        observer.disconnect();
        motion.removeEventListener('change', restart);
        document.removeEventListener('visibilitychange', restart);
      };
    }

    disconnectedCallback() {
      this.dispose?.();
    }

    paint(ctx, t) {
      const {width, height} = ctx.canvas;
      const {sin, cos, exp} = Math;
      const scale = width / this.clientWidth;
      const columns = Math.min(620, Math.round(this.clientWidth * .43));
      // Project strips of a folded sheet. Near tangencies accumulate light.
      for (let layer = 0; layer < 3; layer++) {
        const hot = layer === 2;
        for (let i = 0; i < columns; i++) {
          const x = .18 + .88 * i / columns;
          const u = x * 9 - t;
          const energy = exp(-((x - .88 - .04 * sin(t)) ** 2) * 65);
          const light = hot ? energy : Math.min(1, Math.max(0, (x - .25) * 3));
          if (light < .006) continue;
          const ridge = layer === 0 ? .43 + .19 * sin(7*x - 2.75 + .32*sin(t)) - .18*x
            : layer === 1 ? .58 + .17 * sin(8*x + .4 + .3*cos(t))
            : .64 + .135 * sin(13*x - 6.6 + .45*sin(t));
          ctx.fillStyle = hot ? '#ff542c' : layer ? '#8562ff' : '#496eff';
          const twist = sin(u + layer);
          for (let j = -64; j <= 64; j++) {
            const v = j / 64;
            const z = cos(v * 3 + u * .55);
            const fold = v*v * (.23 + .16*twist) + v * .13 * sin(u + v*3);
            const y = ridge + (layer ? 1 : -1) * fold + .035*sin(u*2 + v*5);
            const grain = sin(i*31.1 + j*71.7) * 1234.5;
            const jitter = grain - Math.floor(grain) - .5;
            const size = scale * (.95 + .28*z + .45*jitter);
            ctx.globalAlpha = light * (.32 + .23*jitter) * (1-v*v);
            ctx.fillRect(width*(x + .016*v*z) + jitter*scale*3,
              height*y + jitter*scale*(3 + 35*v*v), size, size);
          }
        }
      }
    }
  }
  customElements.define('liquid-topology', LiquidTopology);
  const field = document.createElement('liquid-topology');
  field.setAttribute('aria-hidden', 'true');
  document.body.prepend(field);
})();
