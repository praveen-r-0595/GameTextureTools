# This Module is for all functions

import PySimpleGUI as sg
import cv2
import numpy as np
import locations
from finalmapsLocations import *

w, h = sg.Window.get_screen_size()
imgwidth = 350
imgheight = 350

squareimg = (imgwidth, imgwidth)


# This function will resize the image from the given location and then save in folder which is later deleted after updating in app
def createThumbail(location, isGreyscale):
    dsize = (int(imgwidth), int(imgwidth))

    if isGreyscale == False:
        path = cv2.imread(location)
        print(path.shape)
    else:
        path = cv2.imread(location, cv2.IMREAD_GRAYSCALE)
        print(path.shape)

    thumbnail = cv2.resize(path, dsize)

    cv2.imwrite('tempfile.png', thumbnail)


"""
def createNormalMapStyle(imglocation):
    if(imglocation != None):

        heightimage = cv2.imread(imglocation, cv2.IMREAD_GRAYSCALE)
        heightimage = heightimage.astype(np.float32) / 255

        print("This is Height shape")
        print(np.shape(heightimage))

        cv2.imwrite("images/created/heightmap.png", heightimage)


        dx = cv2.Sobel(heightimage, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(heightimage, cv2.CV_64F, 0, 1, ksize=3)

        nx = -dx
        ny = -dy
        nz = 1


        # Normalize the surface normals
        magnitude = cv2.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        nx = nx / magnitude
        ny = ny / magnitude
        nz = nz / magnitude


    #The below will create the normal channels which have to be later merged

    #The 205 value will be strength of normal

        R = (nx + 1) * 128
        G = (ny + 1) * 128
        B = nx

        normal_map = cv2.merge((R, G, B)) #Merge all channels to get the Normal Map

        normal_map = cv2.GaussianBlur(normal_map, (15, 15), 0) # 15, 15. The higher these values are the more image is blurred
        normal_map = cv2.convertScaleAbs(normal_map)

        cv2.imwrite("images/created/normal_map.png", normal_map)

"""


def fNoAlbedoFound():
    sg.popup_no_border("No Albedo Map Found", title='Error')


def packForUE4(size):

    Albedo = cv2.imread(locations.Locations.AlbedoLocation).astype(np.float32)

    '''The below code till write function will make the albedo texture into PBR Values

    inBlack = np.array([0, 0, 0], dtype=np.float32)
    inWhite = np.array([255, 255, 255], dtype=np.float32)
    inGamma = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    outBlack = np.array([0, 0, 0], dtype=np.float32)
    outWhite = np.array([255, 255, 255], dtype=np.float32)

    Albedo = np.array(Albedo)
    Albedo = np.clip((Albedo - inBlack) / (inWhite - inBlack), 0, 255)
    Albedo = (Albedo ** (1 / inGamma)) * (outWhite - outBlack) + outBlack'''

    Albedo = np.clip(Albedo, 40, 240).astype(np.uint8)

    Ab, Ag, Ar = cv2.split(Albedo)

    cv2.imwrite("images/created/Color_map.png", Albedo)
    cv2.imshow("Albedo", Albedo)
    '''PBR Code End'''

    texturesize = int(size)

    ue4Albedo = np.zeros((Albedo.shape[0], Albedo.shape[1], 3), dtype=np.uint32)
    ue4AoRM = np.zeros((Albedo.shape[0], Albedo.shape[1], 3), dtype=np.uint32)
    ue4Normal = np.zeros((Albedo.shape[0], Albedo.shape[1], 3), dtype=np.uint32)
    ue4HEO = np.zeros((Albedo.shape[0], Albedo.shape[1], 3), dtype=np.uint32)


# ue4Albedo[:, :, 0] = Ab
# ue4Albedo[:, :, 1] = Ag
# ue4Albedo[:, :, 2] = Ar

# createdColorimg = ue4Albedo

# cv2.imwrite("createdColor.png", createdColorimg)

# ue4Albedo[0] = Ab
# np.reshape(ue4Albedo, Albedo)
# ue4Albedo[0] = Albedo[0]


def packForUNITY(size):
    texturesize = int(size)
    unityAlbedo = np.zeros([texturesize, texturesize, 3], dtype=np.uint8)
    unityAoRM = np.zeros([100, 100, 3], dtype=np.uint8)
    unityNormal = np.zeros([100, 100, 3], dtype=np.uint8)
    unityHEO = np.zeros([100, 100, 3], dtype=np.uint8)


def printAdds():
    print("Albedo " + str(locations.Locations.AlbedoLocation))
    print("Rough " + str(locations.Locations.RoughLocation))
    print("Metal " + str(locations.Locations.MetalLocation))
    print("Normal " + str(locations.Locations.NormalLocation))
    print("AO " + str(locations.Locations.AOLocation))
    print("Height " + str(locations.Locations.HeightLocation))
    print("Emit " + str(locations.Locations.EmitLocation))
    print("Opacity " + str(locations.Locations.OpacityLocation))


def createHeightlMap(imglocation):
    # Load the height map image

    height_map = cv2.imread(imglocation, cv2.IMREAD_GRAYSCALE)


    cv2.imwrite(vFinalHeight, height_map)

def createNormalMap(imglocation):
    # Load the height map image

    height_map = cv2.imread(imglocation, cv2.IMREAD_GRAYSCALE)

    # Convert the height map to floating point values
    height_map_float = height_map.astype(np.float32) / 255

    # Create an empty image to hold the normal map
    normal_map = np.zeros(height_map.shape + (3,))

    # Set the size of the filter kernel
    kernel_size = 2

    # Create the filter kernel
    kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)

    # Filter the height map to smooth it
    filtered_height_map = cv2.filter2D(height_map_float, -1, kernel)

    # Calculate the image gradients in the x and y directions
    dx = cv2.Sobel(filtered_height_map, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(filtered_height_map, cv2.CV_32F, 0, 1, ksize=3)

    # cv2.imshow("dx", dx)
    # cv2.imshow("dy", dy)

    # Calculate the magnitude and direction of the image gradient
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)

    # Normalize the gradient magnitude to the range [0, 1]
    normalized_magnitude = cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX)

    # Convert the gradient direction to radians
    angle_rad = np.deg2rad(angle)

    # Calculate the x, y, and z components of the normal vector
    normal_x = np.cos(angle_rad) * normalized_magnitude
    normal_y = np.sin(angle_rad) * normalized_magnitude
    normal_z = filtered_height_map

    # Normalize the normal vector
    normal_vector = np.stack([normal_x, normal_y, normal_z], axis=-1)
    normalized_normal_vector = cv2.normalize(normal_vector, None, 0, 1, cv2.NORM_MINMAX)

    # Convert the normalized normal vector to 8-bit integers in the range [0, 255]
    normalized_normal_vector_8bit = (normalized_normal_vector * 255).astype(np.uint8)

    # Copy the normalized normal vector to the normal map image
    normal_map[:, :, 2] = normalized_normal_vector_8bit[:, :, 0]
    normal_map[:, :, 1] = normalized_normal_vector_8bit[:, :, 1]
    normal_map[:, :, 0] = normalized_normal_vector_8bit[:, :, 2]



    # Save the normal map image
    cv2.imwrite(vFinalNormal, normal_map)



