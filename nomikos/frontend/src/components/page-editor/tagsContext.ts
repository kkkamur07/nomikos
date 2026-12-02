import { createContext, useContext } from "react";
import { NO_TAGS, type TagsState } from "./hooks/useTags";

/**
 * The project's tags, provided once by the page editor so the canvas, the
 * region panel and both text surfaces read one vocabulary without threading
 * it through every component between them.
 */
export const TagsContext = createContext<TagsState>(NO_TAGS);

export function useTagsContext(): TagsState {
  return useContext(TagsContext);
}
