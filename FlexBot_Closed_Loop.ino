
#include <Servo.h>

const int joystickXPin = A0;
const int joystickYPin = A1;
const int servoXPin = 9;
const int servoYPin = 10;

Servo servoX;
Servo servoY;

int servoXAngle = 90;
int servoYAngle = 90;
bool serialMode = false;   // true = Python controls; false = joystick controls

void setup() {
  servoX.write(90);
  servoY.write(90);
  servoX.attach(servoXPin);
  servoY.attach(servoYPin);
  Serial.begin(115200);
  Serial.println("READY");
}

void loop() {
  // Check for serial command from Python
  // Expected format: "X:120 Y:60\n"  (angles 0-180)
  // Send "M\n" to switch to manual joystick mode
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd == "M") {
      serialMode = false;
      Serial.println("MODE:MANUAL");
    } else if (cmd.startsWith("X:")) {
      serialMode = true;
      int xIdx = cmd.indexOf("X:") + 2;
      int yIdx = cmd.indexOf("Y:") + 2;
      int xEnd = cmd.indexOf(' ', xIdx);
      servoXAngle = constrain(cmd.substring(xIdx, xEnd).toInt(), 0, 180);
      servoYAngle = constrain(cmd.substring(yIdx).toInt(), 0, 180);
      servoX.write(servoXAngle);
      servoY.write(servoYAngle);
      // Echo back for Python to confirm
      Serial.print("OK X:"); Serial.print(servoXAngle);
      Serial.print(" Y:"); Serial.println(servoYAngle);
    }
  }

  // Manual joystick mode
  if (!serialMode) {
    servoXAngle = map(analogRead(joystickXPin), 0, 1023, 0, 180);
    servoYAngle = map(analogRead(joystickYPin), 0, 1023, 0, 180);
    servoX.write(servoXAngle);
    servoY.write(servoYAngle);
    delay(15);
  }
}
