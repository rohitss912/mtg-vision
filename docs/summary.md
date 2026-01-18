# Summary MTG-Vision

## Requirements

### Phase 1
The main requirements for this project are:
- Hooking to a webcam and on firing the capture button/command, the webcam's feed should be captured to analyze if its a valid MTG card.
- IF its not a in format of a MTG card, the user should be notified and asked to try again.
  - Tips on detecting it is a MTG card:
    - The Gathering (MTG) cards have standard dimensions of 63 mm by 88 mm (approximately 2.48 inches by 3.46 inches).
    - Try to see if the captured image is close to this dimension in pixels.
- Else IF its a valid format of an MTG card, the program should try to deduce the card name and print it to the console.
 - Tips on detecting the card name:
    - The name is usually in the top left corner of the card.
    - The name is usually in a bold font in color black or white.

