import cv2
import numpy as np
import warnings


class LaneTracker:

    def __init__(self):
        self.nwindows = 9
        self.margin = 80
        self.minpix = 50

    def track(self, bird_view):

        if len(bird_view.shape) == 3:
            gray = cv2.cvtColor(bird_view, cv2.COLOR_BGR2GRAY)
        else:
            gray = bird_view.copy()

        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        histogram = np.sum(binary[binary.shape[0] // 2:, :], axis=0)

        out_img = np.dstack((binary, binary, binary))

        midpoint = histogram.shape[0] // 2
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint

        window_height = binary.shape[0] // self.nwindows

        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base

        left_lane_inds = []
        right_lane_inds = []

        for window in range(self.nwindows):

            win_y_low = binary.shape[0] - (window + 1) * window_height
            win_y_high = binary.shape[0] - window * window_height

            win_xleft_low = leftx_current - self.margin
            win_xleft_high = leftx_current + self.margin
            win_xright_low = rightx_current - self.margin
            win_xright_high = rightx_current + self.margin

            cv2.rectangle(out_img, (win_xleft_low, win_y_low),
                          (win_xleft_high, win_y_high), (0,255,0), 2)
            cv2.rectangle(out_img, (win_xright_low, win_y_low),
                          (win_xright_high, win_y_high), (0,255,0), 2)

            good_left_inds = ((nonzeroy >= win_y_low) &
                              (nonzeroy < win_y_high) &
                              (nonzerox >= win_xleft_low) &
                              (nonzerox < win_xleft_high)).nonzero()[0]

            good_right_inds = ((nonzeroy >= win_y_low) &
                               (nonzeroy < win_y_high) &
                               (nonzerox >= win_xright_low) &
                               (nonzerox < win_xright_high)).nonzero()[0]

            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)

            if len(good_left_inds) > self.minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))

            if len(good_right_inds) > self.minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds)
        right_lane_inds = np.concatenate(right_lane_inds)

        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]

        out_img[lefty, leftx] = [255,0,0]
        out_img[righty, rightx] = [0,0,255]

        left_fit = None
        right_fit = None

        if len(leftx) >= 50:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    left_fit = np.polyfit(lefty, leftx, 2)
                except Exception:
                    pass

        if len(rightx) >= 50:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    right_fit = np.polyfit(righty, rightx, 2)
                except Exception:
                    pass

        ploty = np.linspace(0, binary.shape[0]-1, binary.shape[0])

        left_fitx = None
        right_fitx = None

        if left_fit is not None:
            left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
            for i in range(len(ploty)-1):
                cv2.line(out_img,
                         (int(np.clip(left_fitx[i],0,binary.shape[1]-1)), int(ploty[i])),
                         (int(np.clip(left_fitx[i+1],0,binary.shape[1]-1)), int(ploty[i+1])),
                         (0,255,255),3)

        if right_fit is not None:
            right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
            for i in range(len(ploty)-1):
                cv2.line(out_img,
                         (int(np.clip(right_fitx[i],0,binary.shape[1]-1)), int(ploty[i])),
                         (int(np.clip(right_fitx[i+1],0,binary.shape[1]-1)), int(ploty[i+1])),
                         (0,255,255),3)

        return {
            "binary": binary,
            "histogram": histogram,
            "out_img": out_img,
            "leftx": leftx,
            "lefty": lefty,
            "rightx": rightx,
            "righty": righty,
            "left_fit": left_fit,
            "right_fit": right_fit,
            "left_fitx": left_fitx,
            "right_fitx": right_fitx,
            "ploty": ploty
        }
