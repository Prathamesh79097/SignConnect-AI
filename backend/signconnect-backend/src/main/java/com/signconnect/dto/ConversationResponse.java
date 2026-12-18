
package com.signconnect.dto;

import java.time.LocalDateTime;

import com.signconnect.entity.Conversation;

public class ConversationResponse {

    private Long conversationId;
    private String conversationTitle;
    private String language;
    private LocalDateTime startedAt;
    private LocalDateTime endedAt;

    public ConversationResponse() {
    }

    public ConversationResponse(
            Long conversationId,
            String conversationTitle,
            String language,
            LocalDateTime startedAt,
            LocalDateTime endedAt
    ) {
        this.conversationId = conversationId;
        this.conversationTitle = conversationTitle;
        this.language = language;
        this.startedAt = startedAt;
        this.endedAt = endedAt;
    }

    public static ConversationResponse from(Conversation conversation) {
        return new ConversationResponse(
                conversation.getConversationId(),
                conversation.getConversationTitle(),
                conversation.getLanguage(),
                conversation.getStartedAt(),
                conversation.getEndedAt()
        );
    }

    public Long getConversationId() {
        return conversationId;
    }

    public String getConversationTitle() {
        return conversationTitle;
    }

    public String getLanguage() {
        return language;
    }

    public LocalDateTime getStartedAt() {
        return startedAt;
    }

    public LocalDateTime getEndedAt() {
        return endedAt;
    }
}
