### References

https://en.uesp.net/wiki/ESO_Mod:Land_Data_Format

https://en.uesp.net/wiki/ESO_Mod_talk:Land_Data_Format

Discord messages from `@thefalcon19` in the ESO Model Viewer [discord](https://discord.gg/ZaPwNHKQBg)

https://github.com/uesp/uesp-esoapps/blob/master/EsoLand/EsoLand/EsoLand.cpp

https://knockout.chat/thread/12222/

https://en.uesp.net/wiki/ESO_Mod:DAT_File_Contents <-- holy grail of information 

https://github.com/doodlum/eso-shader-tools

![Rockgrove Render](reference_images/rockgrove.png)
![Blackreach Render](reference_images/blackreach.png)


# Documentation

Terrain is built by ZOS in a number of layers, through a number of brushes.

The shader files identify the following brushes:
## Terrain
- Height increase/decrease
- Stamp (brush image)
- Push/pull
- Flatten
- Ramp
- Contour
- Blur

## Texture
- Mask painting
- Swap
- Clear
- Erase
- Colour

## Other
- Hole (Remove ground)
- Navmap
- Resist map (protection mask, preventing height/texture editing)
- Clutter (grass, flowers etc that billboard)

Height is stored in the files as a float between 0 and 1000 units.

The world is split into grid cells of which a 3x3 area is loaded in game. Each cell contains all of the data above, e.g. height, texture, colour etc.

Some parts are scattered in various files such as water.

Above all of the terrain is placed the fixtures. These are the models like trees, buildings et cetera which populate the landscapes. 

These fixtures are stored in similar cells and contain the position and rotation and fileindex of each model that is to appear, as well as light sources and some other data.