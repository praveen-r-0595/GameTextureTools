# Container Class Module

import PySimpleGUI as sg

w, h = sg.Window.get_screen_size()
imgwidth = w / 10
imgheight = h / 10
squareimg = (imgwidth, imgwidth)


class imageContainer:
    def __init__(self, imgadd, buttontext, bkey, imgid):
        self.address = imgadd
        self.btext = buttontext
        self.keyval = bkey
        self.imageid = imgid

        # print(self.keyval)

    def drawLayout(self):
        container = [

            [sg.Image(filename=self.address, size=squareimg, key=self.imageid, )],

            [sg.Canvas(size=(10, 10))],
            [sg.Canvas(size=(100, 1), background_color='#ffffff')],
            [sg.Canvas(size=(10, 10))],

            [sg.FileBrowse(button_text=self.btext, size=(20, 2), key=self.keyval, enable_events=True,
                           file_types=(("Jpeg", "*.jpg"), ("PNG", "*.png"), ("Tiff", "*.tiff"), ("BMP", "*.bmp")))],
            # in PySimpleGui Key value of button is also the event

        ]

        return container
