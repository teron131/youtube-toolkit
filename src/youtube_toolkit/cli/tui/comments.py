"""A comments page as a list, each comment under its likes, where choosing a comment copies it."""

from __future__ import annotations

from typing import ClassVar

from textual import on
from textual.binding import Binding, BindingType
from textual.content import Content
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from . import desktop
from .pages import Comment, CommentsPage


class CommentList(OptionList):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("c", "select", "Copy comment")]

    def __init__(self, page: CommentsPage) -> None:
        self.comments = page.comments
        # The video's facts are the first row, so they scroll away with the comments; disabled, so they can't be chosen.
        header = Option(page.header, disabled=True)
        rows = [Option(_row(comment)) for comment in page.comments]
        rows = rows or [Option("No comments found.", disabled=True)]
        # A None option draws a line between its neighbours.
        super().__init__(header, *(option for row in rows for option in (None, row)))

    @on(OptionList.OptionSelected)
    def _copy(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        try:
            desktop.copy_text(self.comments[event.option_index - 1].text)
        except desktop.ClipboardError as error:
            self.notify(f"Could not copy: {error}", severity="error", markup=False)
            return
        self.notify("Copied the comment")


def _row(comment: Comment) -> Content:
    return Content.assemble((comment.likes, "$accent"), "\n", comment.text)
