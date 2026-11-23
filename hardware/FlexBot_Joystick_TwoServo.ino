#include <Servo.h>

// Define Joystick Pins
const int joystickXPin = A0;  
const int joystickYPin = A1;  

// Define Servo Pins
const int servoXPin = 9;      
const int servoYPin = 10;     

// Create Servo objects
Servo servoX;
Servo servoY;

// Variables
int joyXValue = 0;
int joyYValue = 0;
int servoXAngle = 90;
int servoYAngle = 90;

void setup() {
  // Lock both servos to 90 degrees BEFORE attaching to stop startup twitch
  servoX.write(90);
  servoY.write(90);
  
  // Attach servos
  servoX.attach(servoXPin);
  servoY.attach(servoYPin);

  Serial.begin(9600);
  Serial.println("System ON. Servos are active.");
}

void loop() {
  // Read joystick values continuously
  joyXValue = analogRead(joystickXPin);
  joyYValue = analogRead(joystickYPin);

  // Map 0-1023 joystick range to 0-180 servo degrees
  servoXAngle = map(joyXValue, 0, 1023, 0, 180);
  servoYAngle = map(joyYValue, 0, 1023, 0, 180);

  // Move servos
  servoX.write(servoXAngle);
  servoY.write(servoYAngle);
    
  // Short delay for stability
  delay(15);
}