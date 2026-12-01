import { Component } from '@angular/core';
import { FractalCanvas } from './fractal-canvas/fractal-canvas';

@Component({
  selector: 'app-root',
  imports: [FractalCanvas],
  template: '<app-fractal-canvas />',
})
export class App {}
