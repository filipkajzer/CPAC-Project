// ParticleShapes: particles morph between a SPHERE (sine) and a CUBE (square).
// The morph value (0 = sine/sphere, 1 = square/cube) arrives over OSC on /morph, port 12000,
// sent by hand_wavetable_cv.py. With no OSC for 2 s, the mouse X position is used instead.
//
// Needs the oscP5 library: Sketch > Import Library > Manage Libraries... > "oscP5".

import oscP5.*;
import netP5.*;

int N = 2500;          // number of particles
float R = 220;         // sphere radius

PVector[] sphereT = new PVector[N];
PVector[] cubeT = new PVector[N];
PVector[] pos = new PVector[N];

OscP5 osc;
float pitchTarget = 0.5;   // 0 = low pitch, 1 = high pitch
float pitch = 0.5;
float morphTarget = 0;
float morph = 0;
float prevMorph = 0;
int lastMsg = -10000;

void setup() {
  size(1000, 800, P3D);
  osc = new OscP5(this, 12000);

  for (int i = 0; i < N; i++) {
    // random direction; the same direction gives the particle a spot on the sphere and on the cube
    PVector d = new PVector(randomGaussian(), randomGaussian(), randomGaussian());
    d.normalize();
    sphereT[i] = PVector.mult(d, R);
    float m = max(abs(d.x), max(abs(d.y), abs(d.z)));
    cubeT[i] = PVector.mult(d, 0.85 * R / m);

    pos[i] = PVector.random3D();
    pos[i].mult(random(R * 2));
  }
}

void oscEvent(OscMessage msg) {
  if (msg.checkAddrPattern("/morph")) {
    morphTarget = constrain(msg.get(0).floatValue(), 0, 1);
    lastMsg = millis();
  }
  if (msg.checkAddrPattern("/pitch")) {
    pitchTarget = constrain(msg.get(0).floatValue(), 0, 1);
    lastMsg = millis();
  }
}

void draw() {
  background(8, 10, 16);

  boolean live = millis() - lastMsg < 2000;
  float target = live ? morphTarget : constrain(mouseX / (float) width, 0, 1);
  // without OSC: mouse X = morph, mouse Y = pitch (top of the window = high)
  float pTarget = live ? pitchTarget : constrain(1 - mouseY / (float) height, 0, 1);
  pitch += 0.12 * (pTarget - pitch);
  prevMorph = morph;
  morph += 0.12 * (target - morph);
  float speed = abs(morph - prevMorph);   // how fast the shape is changing

  // HUD (drawn before the 3D transforms)
  fill(160);
  textSize(14);
  text((live ? "hand" : "mouse X") + "   morph " + nf(morph, 1, 2)
       + "   pitch " + nf(pitch, 1, 2)
       + "   " + (morph > 0.5 ? "square / cube" : "sine / sphere"), 20, 28);

  translate(width / 2, height / 2, 0);
  rotateX(-0.35 + 0.15 * sin(frameCount * 0.01));
  rotateY(frameCount * 0.006);

  // hue follows the pitch: low = deep blue, then cyan, green, yellow, high = orange.
  // brightness also rises with pitch (low = dark, high = bright).
  colorMode(HSB, 255);
  color c = color(lerp(170, 10, pitch), 210, lerp(90, 255, pitch));
  colorMode(RGB, 255);
  stroke(c, 210);
  strokeWeight(3);

  // particles scatter while the shape changes, and breathe a little at rest
  float scatter = 0.6 + speed * 600;

  beginShape(POINTS);
  for (int i = 0; i < N; i++) {
    PVector t = PVector.lerp(sphereT[i], cubeT[i], morph);
    pos[i].x += (t.x - pos[i].x) * 0.12 + random(-scatter, scatter);
    pos[i].y += (t.y - pos[i].y) * 0.12 + random(-scatter, scatter);
    pos[i].z += (t.z - pos[i].z) * 0.12 + random(-scatter, scatter);
    vertex(pos[i].x, pos[i].y, pos[i].z);
  }
  endShape();
}
