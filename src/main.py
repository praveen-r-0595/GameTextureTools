import PySimpleGUI as sg
import cv2
import os
from finalmapsLocations import *
from locations import Locations as locs
import functions as fun
import container as cont

sg.theme('Dark Grey 15')  # this make your windows colorful

w, h = sg.Window.get_screen_size()
imgwidth = 350
imgheight = h / 10
squareimg = (imgwidth, imgwidth)

defaultimg = 'images\default.png'

print(w, h)

butimg = cv2.imread('images/button.png')

sg.set_options(ttk_theme='alt', use_ttk_buttons=True, button_element_size=(10,1), border_width=0,)

# Menu Definition
"""
menu_def = [
    ['File', ['Reset', ['Confirm']]],
    ['About'],
]
"""

# Create Container for the images
albedo_cont = cont.imageContainer(defaultimg, 'Albedo', buttonkey='selAlbedo', imgId='Albedoimg',
                                  editID="AlbedoeditKey").fDrawLayout()
rough_cont = cont.imageContainer(defaultimg, 'Roughness', buttonkey='selRough', imgId='Roughimg',
                                 editID="RougheditKey").fDrawLayout()
metal_cont = cont.imageContainer(defaultimg, 'Metallic', buttonkey='selMetal', imgId='Metalimg',
                                 editID="MetaleditKey").fDrawLayout()
normal_cont = cont.imageContainer(defaultimg, 'Normal', buttonkey='selNormal', imgId='Normalimg',
                                  editID="NormaleditKey").fDrawLayout()

height_cont = cont.imageContainer(defaultimg, 'Height', buttonkey='selHeight', imgId='Heightimg',
                                  editID="HeighteditKey").fDrawLayout()
ao_cont = cont.imageContainer(defaultimg, 'AO', buttonkey='selAo', imgId='Aoimg', editID="AOeditKey").fDrawLayout()
emit_cont = cont.imageContainer(defaultimg, 'Emission', buttonkey='selEmission', imgId='Emissionimg',
                                editID="EmissioneditKey").fDrawLayout()
opacity_cont = cont.imageContainer(defaultimg, 'Opacity', buttonkey='selOpacity', imgId='Opacityimg',
                                   editID="OpacityeditKey").fDrawLayout()

middlecolumn = [
    [sg.Canvas(size=(1, 50))],
    # [sg.Menu(menu_def)], #Menu Declaration

    # [sg.Canvas(size=(w, 1))],

    [sg.Column(albedo_cont, element_justification='c'), sg.Column(rough_cont, element_justification='c'),
     sg.Column(metal_cont, element_justification='c'), sg.Column(normal_cont, element_justification='c'), ],

    [sg.Canvas(size=(10, 20))],

    [sg.Column(height_cont, element_justification='c'), sg.Column(ao_cont, element_justification='c'),
     sg.Column(emit_cont, element_justification='c'), sg.Column(opacity_cont, element_justification='c')],
    [sg.Canvas(size=(1, 10))],

]

titleimage = [
    [sg.Image("images/LogoGTT300.png", key="logo", size=(200, 200)), ]
]

bottomRow = [

    [sg.Canvas(size=(200, 1), background_color="#ffffff")],

    [sg.Canvas(size=(1, 2))],

    [sg.Text('Select Save Location', key='justtext')],

    [sg.Multiline('', key='saveloc', size=(20, 2), no_scrollbar=True), ],

    [sg.Canvas(size=(10, 2))],

    [sg.FolderBrowse('Select Location', key='selectLoc', target='selectLoc', enable_events=True, size=(20, 1), )],
    [sg.Button(button_text='Pack Textures', key='packtex', size=(20, 1), mouseover_colors='#006600')],
    [sg.Canvas(size=(200, 1), background_color="#ffffff")],
    [sg.Radio('Unreal Engine', group_id="RADIO1", default=True, key='ue4'), ],
    [sg.Radio('Unity Engine', group_id="RADIO1", default=False, key='unity')], [sg.Canvas(size=(100, 1)), ],
    [sg.Canvas(size=(200, 1), background_color="#ffffff")],
    [sg.Combo(["Irregular", "512", "1024", '2048', '4096'], key="texturesize", default_value='1024', size=(15, 20),), ],

    [sg.Canvas(size=(200, 1), background_color="#ffffff")],

    [sg.Button(button_text='EXIT', key='Exit', size=(10, 1), mouseover_colors="#ff1a1a"), sg.Button(button_text='EDIT', key='editorwindow', size=(10,1)) ],

]

rightColumn = [
    [sg.Column(titleimage, element_justification='c', expand_x=True, expand_y=True), ],
    # [sg.Text("CREATION TOOLS", key='creationtitle', font=("Arial Black", 14))],
    [sg.Canvas(size=(1, 2))],
    [sg.Button(button_text='Create Normal From Albedo', key='createNormal', size=(25, 1) )],
    [sg.Canvas(size=(10, 2))],
    [sg.Button(button_text='Create Height From Albedo', key='createHeight', size=(25, 1), )],
    [sg.Canvas(size=(10, 2))],
    [sg.FilesBrowse(button_text='Load All Maps', key='allmaps', target='allmaps', size=(25, 1), enable_events=True,
                    tooltip="Maps must be prefixed with _mapname(EG: _Albedo, _normal)")],
    [sg.Text("All  Maps must be prefixed with _mapname       (EG: _Albedo, _normal) to load them", size=(35, None),
             font=("Helvetica", 8), text_color="yellow"), ],
    [sg.Column(bottomRow, element_justification='c')]
]


fullLayout = [
    # [sg.Text(text="Texture Packer", key='mainTitle', font=("Helvetica", 32))],

    [
        sg.Column(middlecolumn, element_justification='c', expand_x=True, expand_y=True),
        sg.Canvas(size=(1, 900), background_color="#ffffff"),
        sg.Column(rightColumn, element_justification='c', )
    ],

]


editWindowLeft= [
    [sg.Image(source=vFinalNormal ,size=(500, 500))],
]
editWindowRight = [
    [sg.Slider(range=(0, 100), default_value=50, resolution=1, size=(40, 10), orientation='horizontal', key='slidval1',
               enable_events=True, disable_number_display=True),
     sg.Text(text=int(50), key='slidervalue1', font=("Arial Black", 14))],
    [sg.Slider(range=(0, 100), default_value=50, resolution=1, size=(40, 10), orientation='horizontal', key='slidval2',
               enable_events=True, disable_number_display=True),
     sg.Text(text=int(50), key='slidervalue2', font=("Arial Black", 14))],
]

editWindowFull = [
    [sg.Column(editWindowLeft, element_justification='c'),sg.Column(editWindowRight, element_justification='c')],
]

#The Below code is to create a new window while keeping main window blocked. you can also use new thread to use main window withour blocking
def CreateEditWindow():
    editWindow = None
    editWindow = sg.Window('Edit Window', editWindowFull, keep_on_top=True).finalize()
    while True:
        editevent, editvalues = editWindow.read()
        if editevent == 'slidval1':
            editWindow['slidervalue1'].update(int(editvalues['slidval1']))

        if editevent == sg.WINDOW_CLOSED or editevent == 'Exit':
            print('editwindow closed')
            break
    editWindow.close()





# Main Window Component
window = sg.Window('Games Texture Packer', fullLayout, size=(w, h), no_titlebar=False, grab_anywhere=True,
                   element_justification='c', element_padding=5, resizable=True, ttk_theme="clam", font=("Helvetica", 12),
                   location=(w - 1020, 5), margins=(5, 5), keep_on_top=False, titlebar_background_color='#060606').finalize()
window.set_icon("images\Icon.ico")
window.Maximize()

# Event Loop (for buttons event id is also the key)
while True:  # Event Loop
    event, values = window.read()  # This functions will store all events and values of windows in respective variables



    if event == 'editorwindow':
        CreateEditWindow()

    if event == 'allmaps':

        mapslocation = values['allmaps'].split(';')

        totalnumbers = len(mapslocation)

        for i in range(totalnumbers):
            print(mapslocation[i])
            mapslocation[i].lower()

            if '_Albedo' in mapslocation[i]:
                fullAlbedo = mapslocation[i]
            if '_normal' in mapslocation[i]:
                fullNormal = mapslocation[i]

        print(fullAlbedo)
        print(fullNormal)

    if event == sg.WIN_CLOSED or event == 'Exit':
        break

    if event == 'selectLoc':
        locs.SaveLocation = values['selectLoc']
        window['saveloc'].update(values['selectLoc'])
        window['justtext'].update('Current Save Location')
        print(locs.SaveLocation)

        # The below code will update the image
        # window['img1'].update(values['selectLoc'], visible=True, size=squareimg)

    # Albedo Image Update
    if event == 'selAlbedo':
        print("enter Albedo Function")

        locs.AlbedoLocation = values['selAlbedo']
        fun.createThumbail(locs.AlbedoLocation, False)
        print(locs.AlbedoLocation)

        window['Albedoimg'].update('tempfile.png', visible=True,
                                   size=squareimg)  # update the image with key "Albedoimg"

        os.remove('tempfile.png')

    # Roughness Image Update
    if event == 'selRough':
        locs.RoughLocation = values['selRough']
        fun.createThumbail(locs.RoughLocation, True)

        window['Roughimg'].update('tempfile.png', visible=True, size=squareimg)  # update the image with key "Roughimg"

        os.remove('tempfile.png')

    # Metal Image Update
    if event == 'selMetal':
        locs.MetalLocation = values['selMetal']
        fun.createThumbail(locs.MetalLocation, True)

        window['Metalimg'].update('tempfile.png', visible=True, size=squareimg)  # update the image with key "Albedoimg"

        os.remove('tempfile.png')

    # Normal Imager Update
    if event == 'selNormal':
        locs.NormalLocation = values['selNormal']
        fun.createThumbail(locs.NormalLocation, False)

        window['Normalimg'].update('tempfile.png', visible=True,
                                   size=squareimg)  # update the image with key "Normalimg"

        os.remove('tempfile.png')

    # Height Image Update
    if event == 'selHeight':
        locs.HeightLocation = values['selHeight']
        fun.createThumbail(locs.HeightLocation, True)

        window['Heightimg'].update('tempfile.png', visible=True,
                                   size=squareimg)  # update the image with key "Albedoimg"

        os.remove('tempfile.png')

    # AO Image Update
    if event == 'selAo':
        locs.AOLocation = values['selAo']
        fun.createThumbail(locs.AOLocation, True)

        window['Aoimg'].update('tempfile.png', visible=True, size=squareimg)  # update the image with key "Albedoimg"

        os.remove('tempfile.png')

    # Emission Image Update
    if event == 'selEmission':
        locs.EmitLocation = values['selEmission']
        fun.createThumbail(locs.EmitLocation, True)

        window['Emissionimg'].update('tempfile.png', visible=True,
                                     size=squareimg)  # update the image with key "Albedoimg"

        os.remove('tempfile.png')

    # Opacity Image Update
    if event == 'selOpacity':
        locs.OpacityLocation = values['selOpacity']
        fun.createThumbail(locs.OpacityLocation, True)

        window['Opacityimg'].update('tempfile.png', visible=True,
                                    size=squareimg)  # update the image with key "Albedoimg"

        os.remove('tempfile.png')

    if event == 'packtex':
        if values['ue4'] == True:
            fun.packForUE4(values["texturesize"])

        if values['unity'] == True:
            print('Unity textures packed')

        # fun.printAdds()

    if event == "createNormal":
        if locs.AlbedoLocation == None:
            fun.fNoAlbedoFound()

        else:

            fun.createNormalMap(locs.AlbedoLocation)

            #fun.createThumbail(vFinalNormal, isGreyscale=False)

            # window['Normalimg'].update('tempfile.png')
            # os.remove('tempfile.png')

    if event == "createHeight":
        if locs.AlbedoLocation == None:
            fun.fNoAlbedoFound()

        else:

            fun.createHeightlMap(locs.AlbedoLocation)

window.close()

# window['key'] will access the object element with the key given. Which can be updated then with update method.
# values['key'] can be used to get the value of the key directly
