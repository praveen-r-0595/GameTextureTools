# Container Class Module

import PySimpleGUI as sg

w, h = sg.Window.get_screen_size()
imgwidth = 350
imgheight = h / 10
squareimg = (imgwidth, imgwidth)


class imageContainer:
    def __init__(self, imgaddress, buttontext, buttonkey, imgId, editID):
        self.address = imgaddress
        self.buttontext = buttontext
        self.buttonKey = buttonkey
        self.imageKey = imgId
        self.EditID = editID
        # print(self.keyval)

    def fDrawLayout(self):
        container = [

            [sg.Image(filename=self.address, size=squareimg, key=self.imageKey, expand_x=True, expand_y=True)],


            [sg.Canvas(size=(10,2))],
            [sg.FileBrowse( button_text=self.buttontext, size=(20, 1), key=self.buttonKey, enable_events=True,
                           file_types=(("Jpeg", "*.jpg"), ("PNG", "*.png"), ("Tiff", "*.tiff"), ("BMP", "*.bmp")), target=self.buttonKey),
             sg.Button(button_text='Edit', key = self.EditID, size = (10, 1), enable_events=True)],


            # in PySimpleGui Key value of button is also the event

        ]

        return container

